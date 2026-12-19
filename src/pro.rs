//! Rukh Pro 1.2: high-strength chess engine with:
//! - Lock-free SharedTt with generation (age) and depth-preferred replacement
//! - Lazy SMP multi-threading with aggregated node counts
//! - Zero-heap-allocation stack move picking (partial selection sort)
//! - Pawn Hash Table (256 KB per worker) for fast pawn-structure caching
//! - Pawn Correction History (adjusts static_eval from search residuals)
//! - Aspiration Windows with dynamic widening
//! - Improving flag, Razoring, Reverse Futility Pruning, Futility Pruning
//! - ProbCut (reduced capture cutoff)
//! - Null-Move Pruning with Verification Search at high depth
//! - Singular Extensions + Multi-Cut (exclusion search)
//! - Main-search & qsearch SEE pruning + Quiet History Pruning
//! - 1-ply & 2-ply Continuation History, Capture History, Countermove & Gravity History
//! - Rich Eval: PeSTO, Mobility, King Attackers Zone, Pawn Shield, Outposts,
//!   Rook on 7th, Connected/Doubled/Isolated pawns, Opposite-Colored Bishops scaling

use super::eval::{eval_white, role_index, PIECE_VALUE};
use super::lite::to_score;
use super::see::see_square;
use super::{hash_position, Analyzer, Limits, PvLine, Score, SearchInfo};
use shakmaty::{Bitboard, Board, Chess, Color, File, Move, Position, Rank, Role, Square};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - 1000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 104;

const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;

const HISTORY_MAX: i32 = 16_384;
const CORR_SIZE: usize = 16_384;
const CORR_MAX: i32 = 1024;
const PAWN_TT_SIZE: usize = 16_384;

#[inline]
fn encode(m: &Move) -> u16 {
    let from = m.from().map(|s| usize::from(s) as u16).unwrap_or(0);
    let to = usize::from(m.to()) as u16;
    let promo = m.promotion().map(|r| role_index(r) as u16).unwrap_or(7);
    from | (to << 6) | (promo << 12)
}

#[inline]
fn pawn_hash(board: &Board) -> u64 {
    let wp = board.by_color(Color::White) & board.pawns();
    let bp = board.by_color(Color::Black) & board.pawns();
    let mut h = wp.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ bp.0.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score + ply as i32
    } else if score < -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score - ply as i32
    } else if score < -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

/// Lock-free atomic transposition table entry packed into 2 x u64 for Lazy SMP.
/// `data` layout: mv:16 | score:16 (i16) | depth:8 (i8) | flag:8 | age:8 | pad:8
struct AtomicTtEntry {
    key: AtomicU64,
    data: AtomicU64,
}

impl AtomicTtEntry {
    fn new() -> Self {
        AtomicTtEntry {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

pub struct SharedTt {
    entries: Vec<AtomicTtEntry>,
    mask: usize,
    generation: AtomicU8,
}

impl SharedTt {
    pub fn new(hash_mb: usize) -> Self {
        let wanted = (hash_mb.max(4) * 1024 * 1024) / 16;
        let mut size = 1usize;
        while size * 2 <= wanted {
            size *= 2;
        }
        let mut entries = Vec::with_capacity(size);
        for _ in 0..size {
            entries.push(AtomicTtEntry::new());
        }
        SharedTt {
            entries,
            mask: size - 1,
            generation: AtomicU8::new(1),
        }
    }

    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed);
        let next = g.wrapping_add(1).max(1);
        self.generation.store(next, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.data.store(0, Ordering::Relaxed);
            e.key.store(0, Ordering::Relaxed);
        }
        self.generation.store(1, Ordering::Relaxed);
    }

    #[inline]
    fn current_age(&self) -> u8 {
        self.generation.load(Ordering::Relaxed)
    }

    #[inline]
    fn probe(&self, key: u64) -> Option<(u16, i32, i32, u8)> {
        let e = &self.entries[(key as usize) & self.mask];
        let d = e.data.load(Ordering::Relaxed);
        let k = e.key.load(Ordering::Relaxed);
        if (k ^ d) != key || d == 0 {
            return None;
        }
        let mv = (d & 0xFFFF) as u16;
        let score = ((d >> 16) as u16) as i16 as i32;
        let depth = ((d >> 32) as u8) as i8 as i32;
        let flag = ((d >> 40) & 0xFF) as u8;
        if flag == 0 {
            None
        } else {
            Some((mv, score, depth, flag))
        }
    }

    #[inline]
    fn store(&self, key: u64, mv: u16, score: i32, depth: i32, flag: u8) {
        let e = &self.entries[(key as usize) & self.mask];
        let age = self.current_age();
        let old_d = e.data.load(Ordering::Relaxed);
        let old_k = e.key.load(Ordering::Relaxed);
        let mut store_mv = mv;

        if old_d != 0 {
            let old_key_match = (old_k ^ old_d) == key;
            let old_depth = ((old_d >> 32) as u8) as i8 as i32;
            let old_age = ((old_d >> 48) & 0xFF) as u8;
            let old_flag = ((old_d >> 40) & 0xFF) as u8;
            if old_key_match {
                if mv == 0 {
                    store_mv = (old_d & 0xFFFF) as u16;
                }
                if flag != EXACT && old_age == age && old_depth > depth + 1 && old_flag != 0 {
                    return;
                }
            } else if old_age == age && old_depth > depth + 2 && flag != EXACT {
                return;
            }
        }

        let s16 = (score.clamp(-INF, INF) as i16) as u16 as u64;
        let d8 = (depth.clamp(-1, 127) as i8) as u8 as u64;
        let data = (store_mv as u64)
            | (s16 << 16)
            | (d8 << 32)
            | ((flag as u64) << 40)
            | ((age as u64) << 48);
        e.data.store(data, Ordering::Relaxed);
        e.key.store(key ^ data, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Default)]
struct PawnTtEntry {
    key: u64,
    score: i32,
}

#[inline]
fn file_bb(f: u32) -> Bitboard {
    Bitboard(0x0101_0101_0101_0101u64 << f)
}

#[inline]
fn king_zone(ksq: Square) -> Bitboard {
    let kf = i32::from(u32::from(ksq.file()) as u8);
    let kr = i32::from(u32::from(ksq.rank()) as u8);
    let mut mask = 0u64;
    for df in -1..=1 {
        for dr in -1..=1 {
            let f = kf + df;
            let r = kr + dr;
            if (0..8).contains(&f) && (0..8).contains(&r) {
                mask |= 1u64 << (r * 8 + f);
            }
        }
    }
    Bitboard(mask)
}

#[inline]
fn pawn_structure_score(board: &Board) -> i32 {
    let mut score = 0i32;
    let wp = board.by_color(Color::White) & board.pawns();
    let bp = board.by_color(Color::Black) & board.pawns();

    for (color, our_pawns) in [(Color::White, wp), (Color::Black, bp)] {
        let sign = if color == Color::White { 1 } else { -1 };
        let mut pen = 0i32;
        let mut bonus = 0i32;

        for f in 0..8u32 {
            let fm = file_bb(f);
            let col_pawns = our_pawns & fm;
            let cnt = col_pawns.count() as i32;
            if cnt > 1 {
                pen += (cnt - 1) * 14;
            }
            if cnt > 0 {
                let mut adj = 0u64;
                if f > 0 {
                    adj |= file_bb(f - 1).0;
                }
                if f < 7 {
                    adj |= file_bb(f + 1).0;
                }
                if (our_pawns & Bitboard(adj)).is_empty() {
                    pen += 13;
                } else {
                    // Connected pawns bonus (subtle, scales safely).
                    for sq in col_pawns {
                        let rel = u32::from(color.relative_rank(sq.rank())) as i32;
                        if rel >= 2 && rel <= 5 {
                            bonus += rel * 2;
                        }
                    }
                }
            }
        }
        score += sign * (bonus - pen);
    }
    score
}

/// Fast non-cached part of evaluation: PeSTO + Mobility + King Safety + Outposts + Rook 7th + OCB scaling.
fn evaluate_pro_inner(pos: &Chess, pawn_tt: &mut [PawnTtEntry], pkey: u64) -> i32 {
    let board = pos.board();
    let mut score = eval_white(board);

    // 1. Cached pawn structure score.
    let pidx = (pkey as usize) & (PAWN_TT_SIZE - 1);
    let pscore = if pawn_tt[pidx].key == pkey && pkey != 0 {
        pawn_tt[pidx].score
    } else {
        let s = pawn_structure_score(board);
        pawn_tt[pidx] = PawnTtEntry { key: pkey, score: s };
        s
    };
    score += pscore;

    let white_king_zone = board.king_of(Color::White).map(king_zone).unwrap_or(Bitboard::EMPTY);
    let black_king_zone = board.king_of(Color::Black).map(king_zone).unwrap_or(Bitboard::EMPTY);
    let wp = board.by_color(Color::White) & board.pawns();
    let bp = board.by_color(Color::Black) & board.pawns();

    for color in [Color::White, Color::Black] {
        let sign = if color == Color::White { 1 } else { -1 };
        let ours = board.by_color(color);
        let our_pawns = if color == Color::White { wp } else { bp };
        let their_pawns = if color == Color::White { bp } else { wp };
        let enemy_kzone = if color == Color::White {
            black_king_zone
        } else {
            white_king_zone
        };
        let opp_has_queen = (board.by_color(color.other()) & board.queens()).any();
        let seventh = if color == Color::White { Rank::Seventh } else { Rank::Second };

        // 2. Mobility + King Attackers Weight + Outposts + Rook on 7th.
        let mut mob = 0i32;
        let mut king_attackers = 0i32;
        let mut king_attack_units = 0i32;
        let mut pos_bonus = 0i32;

        for sq in ours & board.knights() {
            let att = board.attacks_from(sq) & !ours;
            mob += att.count() as i32 * 4;
            let kz = att & enemy_kzone;
            if kz.any() {
                king_attackers += 1;
                king_attack_units += 2 * kz.count() as i32;
            }
            // Knight outpost on ranks 4-6.
            let rel_r = u32::from(color.relative_rank(sq.rank()));
            if (3..=5).contains(&rel_r) {
                let f = u32::from(sq.file());
                let mut adj = 0u64;
                if f > 0 {
                    adj |= file_bb(f - 1).0;
                }
                if f < 7 {
                    adj |= file_bb(f + 1).0;
                }
                let ahead = match color {
                    Color::White => !0u64 << (8 * (u32::from(sq.rank()) + 1)),
                    Color::Black => {
                        let r = u32::from(sq.rank());
                        if r == 0 { 0 } else { !0u64 >> (8 * (8 - r)) }
                    }
                };
                if (their_pawns & Bitboard(adj & ahead)).is_empty() {
                    pos_bonus += 16;
                }
            }
        }

        for sq in ours & board.bishops() {
            let att = board.attacks_from(sq) & !ours;
            mob += att.count() as i32 * 4;
            let kz = att & enemy_kzone;
            if kz.any() {
                king_attackers += 1;
                king_attack_units += 2 * kz.count() as i32;
            }
        }

        for sq in ours & board.rooks() {
            let att = board.attacks_from(sq) & !ours;
            mob += att.count() as i32 * 2;
            let kz = att & enemy_kzone;
            if kz.any() {
                king_attackers += 1;
                king_attack_units += 3 * kz.count() as i32;
            }
            if sq.rank() == seventh {
                pos_bonus += 20;
            }
        }

        for sq in ours & board.queens() {
            let att = board.attacks_from(sq) & !ours;
            mob += att.count() as i32;
            let kz = att & enemy_kzone;
            if kz.any() {
                king_attackers += 1;
                king_attack_units += 5 * kz.count() as i32;
            }
        }

        // Quadratic king danger when 2+ pieces attack enemy king zone.
        let king_danger = if king_attackers >= 2 {
            (king_attack_units * king_attack_units * 2).min(260)
        } else {
            0
        };

        // 3. Own King Safety: pawn shield + open files near king.
        let mut shield = 0i32;
        if let Some(ksq) = board.king_of(color) {
            let kf = u32::from(ksq.file());
            let kr = u32::from(ksq.rank());
            let forward = if color == Color::White {
                kr.saturating_add(1).min(7)
            } else {
                kr.saturating_sub(1)
            };
            for df in -1i32..=1 {
                if let Some(f) = kf.checked_add_signed(df).filter(|&x| x < 8) {
                    let s = Square::from_coords(File::new(f), Rank::new(forward));
                    if our_pawns.contains(s) {
                        shield += 14;
                    } else if opp_has_queen {
                        let fm = file_bb(f);
                        if (our_pawns & fm).is_empty() {
                            shield -= if (their_pawns & fm).is_empty() { 20 } else { 10 };
                        }
                    }
                }
            }
        }

        score += sign * (mob + pos_bonus + king_danger + shield);
    }

    // 4. Opposite-colored bishops endgame scaling.
    let wb = board.by_color(Color::White) & board.bishops();
    let bb = board.by_color(Color::Black) & board.bishops();
    if wb.count() == 1
        && bb.count() == 1
        && (board.rooks() | board.queens() | board.knights()).is_empty()
    {
        if let (Some(wsq), Some(bsq)) = (wb.first(), bb.first()) {
            if wsq.is_light() != bsq.is_light() {
                score /= 2;
            }
        }
    }

    let tempo = 12;
    if pos.turn() == Color::White {
        score + tempo
    } else {
        -score + tempo
    }
}

/// Public evaluation entry point (without pawn hash reuse).
pub fn evaluate_pro(pos: &Chess) -> i32 {
    let mut dummy = [PawnTtEntry::default(); 1];
    let board = pos.board();
    let mut score = eval_white(board) + pawn_structure_score(board);
    let _ = &mut dummy;
    let tempo = 12;
    if pos.turn() == Color::White {
        score += tempo;
    } else {
        score = -score + tempo;
    }
    score
}

/// Partial selection sort: moves the highest-scoring item in `[idx..len]` to `idx`.
#[inline]
fn pick_best(moves: &mut [Move], scores: &mut [i32], idx: usize) {
    let mut best_i = idx;
    let mut best_s = scores[idx];
    for j in (idx + 1)..moves.len() {
        if scores[j] > best_s {
            best_s = scores[j];
            best_i = j;
        }
    }
    if best_i != idx {
        moves.swap(idx, best_i);
        scores.swap(idx, best_i);
    }
}

struct Worker {
    tt: Arc<SharedTt>,
    pawn_tt: Box<[PawnTtEntry]>,
    pawn_corr: Box<[i32]>,
    killers: [[u16; 2]; MAX_PLY],
    history: Box<[[i32; 64]; 64]>,
    cont_history: Box<[[i32; 64]; 64]>,
    capture_history: Box<[[[i32; 6]; 64]; 6]>,
    countermoves: Box<[[u16; 64]; 64]>,
    eval_stack: [i32; MAX_PLY],
    prev_moves: [u16; MAX_PLY],
    hashes: Vec<u64>,
    pv: Vec<Vec<Move>>,
    nodes: u64,
    total_nodes: Arc<AtomicU64>,
    start: Instant,
    deadline_ms: Option<u64>,
    node_limit: Option<u64>,
    stopped: bool,
    lmr: [[u8; 64]; 64],
    excluded_move: u16,
    root_depth: i32,
}

impl Worker {
    fn new(tt: Arc<SharedTt>, total_nodes: Arc<AtomicU64>) -> Self {
        let mut lmr = [[0u8; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = 0.78 + (d as f64).ln() * (m as f64).ln() / 2.0;
                *cell = r.max(0.0) as u8;
            }
        }
        Worker {
            tt,
            pawn_tt: vec![PawnTtEntry::default(); PAWN_TT_SIZE].into_boxed_slice(),
            pawn_corr: vec![0i32; CORR_SIZE].into_boxed_slice(),
            killers: [[0; 2]; MAX_PLY],
            history: Box::new([[0; 64]; 64]),
            cont_history: Box::new([[0; 64]; 64]),
            capture_history: Box::new([[[0; 6]; 64]; 6]),
            countermoves: Box::new([[0; 64]; 64]),
            eval_stack: [0; MAX_PLY],
            prev_moves: [0; MAX_PLY],
            hashes: Vec::with_capacity(512),
            pv: vec![Vec::new(); MAX_PLY + 1],
            nodes: 0,
            total_nodes,
            start: Instant::now(),
            deadline_ms: None,
            node_limit: None,
            stopped: false,
            lmr,
            excluded_move: 0,
            root_depth: 1,
        }
    }

    #[inline]
    fn eval(&mut self, pos: &Chess, pkey: u64) -> i32 {
        evaluate_pro_inner(pos, &mut self.pawn_tt, pkey)
    }

    #[inline]
    fn correct_eval(&self, raw_eval: i32, pkey: u64, turn: Color) -> i32 {
        let idx = ((pkey as usize) ^ usize::from(turn == Color::Black)) & (CORR_SIZE - 1);
        (raw_eval + self.pawn_corr[idx] / 16).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn update_corr(&mut self, pkey: u64, turn: Color, depth: i32, diff: i32) {
        let idx = ((pkey as usize) ^ usize::from(turn == Color::Black)) & (CORR_SIZE - 1);
        let weight = (depth * depth).min(64);
        let scaled = (diff * 16).clamp(-CORR_MAX, CORR_MAX);
        let cur = self.pawn_corr[idx];
        let next = (cur * (256 - weight) + scaled * weight) / 256;
        self.pawn_corr[idx] = next.clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline]
    fn check_stop(&mut self, stop: &AtomicBool) {
        if self.nodes & 1023 == 0 {
            self.total_nodes.fetch_add(1024, Ordering::Relaxed);
            if stop.load(Ordering::Relaxed) {
                self.stopped = true;
            }
            if let Some(d) = self.deadline_ms {
                if self.start.elapsed().as_millis() as u64 >= d {
                    self.stopped = true;
                }
            }
            if let Some(n) = self.node_limit {
                if self.nodes >= n {
                    self.stopped = true;
                }
            }
        }
    }

    fn is_repetition(&self, key: u64, halfmoves: u32) -> bool {
        let n = self.hashes.len();
        if n < 2 {
            return false;
        }
        let limit = (halfmoves as usize).min(n);
        let mut i = 2;
        while i <= limit {
            if self.hashes[n - i] == key {
                return true;
            }
            i += 2;
        }
        false
    }

    #[inline]
    fn order_score(&self, m: &Move, tt_move: u16, cm: u16, prev1_to: usize, prev2_to: usize, ply: usize) -> i32 {
        let code = encode(m);
        if code == tt_move {
            return 20_000_000;
        }
        let to = usize::from(m.to());
        if let Some(victim) = m.capture() {
            let att_i = role_index(m.role());
            let vic_i = role_index(victim);
            return 2_000_000
                + PIECE_VALUE[vic_i] * 16
                - att_i as i32
                + self.capture_history[att_i][to][vic_i] / 4;
        }
        if m.promotion() == Some(Role::Queen) {
            return 1_800_000;
        }
        if ply < MAX_PLY {
            if self.killers[ply][0] == code {
                return 1_500_000;
            }
            if self.killers[ply][1] == code {
                return 1_400_000;
            }
        }
        if code == cm && cm != 0 {
            return 1_200_000;
        }
        let from = m.from().map(usize::from).unwrap_or(0);
        self.history[from][to] + self.cont_history[prev1_to][to] + self.cont_history[prev2_to][to] / 2
    }

    #[inline]
    fn gravity_update(entry: &mut i32, bonus: i32) {
        let clamped = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
        *entry += clamped - (*entry * clamped.abs()) / HISTORY_MAX;
    }

    #[inline]
    fn update_quiet_history(&mut self, from: usize, to: usize, prev1_to: usize, prev2_to: usize, bonus: i32) {
        Self::gravity_update(&mut self.history[from][to], bonus);
        Self::gravity_update(&mut self.cont_history[prev1_to][to], bonus);
        Self::gravity_update(&mut self.cont_history[prev2_to][to], bonus / 2);
    }

    #[inline]
    fn update_capture_history(&mut self, m: &Move, bonus: i32) {
        if let Some(victim) = m.capture() {
            let att_i = role_index(m.role());
            let vic_i = role_index(victim);
            let to = usize::from(m.to());
            Self::gravity_update(&mut self.capture_history[att_i][to][vic_i], bonus);
        }
    }

    fn qsearch(&mut self, pos: &Chess, mut alpha: i32, beta: i32, ply: usize, stop: &AtomicBool) -> i32 {
        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }
        let in_check = pos.is_check();
        let pkey = pawn_hash(pos.board());
        if ply >= MAX_PLY - 1 {
            let e = self.eval(pos, pkey);
            return self.correct_eval(e, pkey, pos.turn());
        }

        let mut moves = if in_check {
            let m = pos.legal_moves();
            if m.is_empty() {
                return -MATE + ply as i32;
            }
            m
        } else {
            let raw = self.eval(pos, pkey);
            let stand = self.correct_eval(raw, pkey, pos.turn());
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
            pos.capture_moves()
        };

        let len = moves.len();
        if len == 0 {
            return alpha;
        }
        let mut scores = [0i32; 256];
        for i in 0..len {
            scores[i] = self.order_score(&moves[i], 0, 0, 0, 0, MAX_PLY);
        }

        let mut best = if in_check { -INF } else { alpha };
        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            let m = &moves[i];
            let mut child = pos.clone();
            child.play_unchecked(m);
            if !in_check && m.promotion().is_none() {
                let cap_val = m.capture().map(|r| PIECE_VALUE[role_index(r)]).unwrap_or(0);
                let net = cap_val + see_square(child.board(), m.to());
                if net < -60 {
                    continue;
                }
            }
            let score = -self.qsearch(&child, -beta, -alpha, ply + 1, stop);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
            }
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    self.update_capture_history(m, 512);
                    break;
                }
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Chess,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
        stop: &AtomicBool,
    ) -> i32 {
        self.pv[ply].clear();
        let key = hash_position(pos);
        let pv_node = beta - alpha > 1;

        if ply > 0 {
            if pos.halfmoves() >= 100 || pos.is_insufficient_material() {
                return 0;
            }
            if self.is_repetition(key, pos.halfmoves()) {
                return 0;
            }
            let a = alpha.max(-MATE + ply as i32);
            let b = beta.min(MATE - ply as i32 - 1);
            if a >= b {
                return a;
            }
        }

        let in_check = pos.is_check();
        if in_check && (ply as i32) < self.root_depth * 2 {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, stop);
        }
        let pkey = pawn_hash(pos.board());
        if ply >= MAX_PLY - 1 {
            let e = self.eval(pos, pkey);
            return self.correct_eval(e, pkey, pos.turn());
        }

        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }

        let mut tt_move = 0u16;
        let mut tt_score = 0i32;
        let mut tt_depth = -1i32;
        let mut tt_flag = 0u8;
        let is_singular_search = self.excluded_move != 0;

        if !is_singular_search {
            if let Some((mv, s_raw, d, flag)) = self.tt.probe(key) {
                tt_move = mv;
                tt_score = score_from_tt(s_raw, ply);
                tt_depth = d;
                tt_flag = flag;
                if !pv_node && d >= depth && ply > 0 {
                    match flag {
                        EXACT => return tt_score,
                        LOWER if tt_score >= beta => return tt_score,
                        UPPER if tt_score <= alpha => return tt_score,
                        _ => {}
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR).
        if depth >= 4 && tt_move == 0 && !is_singular_search {
            depth -= 1;
        }

        let raw_eval = if in_check { -INF } else { self.eval(pos, pkey) };
        let static_eval = if in_check {
            -INF
        } else {
            self.correct_eval(raw_eval, pkey, pos.turn())
        };
        self.eval_stack[ply] = static_eval;
        let improving = !in_check
            && if ply >= 2 && self.eval_stack[ply - 2] != -INF {
                static_eval > self.eval_stack[ply - 2]
            } else if ply >= 4 && self.eval_stack[ply - 4] != -INF {
                static_eval > self.eval_stack[ply - 4]
            } else {
                false
            };

        if !pv_node && !in_check && ply > 0 && !is_singular_search {
            // Razoring at depth 1-2.
            if depth <= 2 && static_eval + 260 * depth < alpha {
                let q = self.qsearch(pos, alpha, beta, ply, stop);
                if q < alpha {
                    return q;
                }
            }
            // Reverse futility pruning.
            let rfp_margin = if improving { 85 * depth } else { 65 * depth };
            if depth <= 7 && static_eval - rfp_margin >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }
            // Null move pruning + Verification search at depth >= 12.
            let us = pos.turn();
            let non_pawn = pos.board().by_color(us) & !(pos.board().pawns() | pos.board().kings());
            if allow_null && depth >= 3 && static_eval >= beta && non_pawn.any() {
                if let Ok(null_pos) = pos.clone().swap_turn() {
                    let r = 3 + depth / 4 + i32::from(!improving);
                    self.hashes.push(key);
                    self.prev_moves[ply] = 0;
                    let score = -self.negamax(&null_pos, depth - r, -beta, -beta + 1, ply + 1, false, stop);
                    self.hashes.pop();
                    if self.stopped {
                        return 0;
                    }
                    if score >= beta && score < MATE_BOUND {
                        if depth >= 12 {
                            let verif = self.negamax(pos, depth - r, beta - 1, beta, ply, false, stop);
                            if self.stopped {
                                return 0;
                            }
                            if verif >= beta {
                                return score;
                            }
                        } else {
                            return score;
                        }
                    }
                }
            }
            // ProbCut: prune whole node if a strong capture beats beta + margin at reduced depth.
            if depth >= 5 && beta.abs() < MATE_BOUND && static_eval + 180 >= beta {
                let prob_beta = beta + 180;
                let mut caps = pos.capture_moves();
                let clen = caps.len();
                let mut cscores = [0i32; 256];
                for i in 0..clen {
                    cscores[i] = self.order_score(&caps[i], tt_move, 0, 0, 0, ply);
                }
                for i in 0..clen {
                    pick_best(&mut caps[..clen], &mut cscores[..clen], i);
                    let cm = &caps[i];
                    let mut child = pos.clone();
                    child.play_unchecked(cm);
                    let cap_val = cm.capture().map(|r| PIECE_VALUE[role_index(r)]).unwrap_or(0);
                    if cm.promotion().is_none() && cap_val + see_square(child.board(), cm.to()) < 0 {
                        continue;
                    }
                    self.hashes.push(key);
                    self.prev_moves[ply] = encode(cm);
                    let mut s = -self.qsearch(&child, -prob_beta, -prob_beta + 1, ply + 1, stop);
                    if s >= prob_beta {
                        s = -self.negamax(&child, depth - 4, -prob_beta, -prob_beta + 1, ply + 1, true, stop);
                    }
                    self.hashes.pop();
                    if self.stopped {
                        return 0;
                    }
                    if s >= prob_beta {
                        self.tt.store(key, encode(cm), score_to_tt(s, ply), depth - 3, LOWER);
                        return s;
                    }
                }
            }
        }

        let mut moves = pos.legal_moves();
        let len = moves.len();
        if len == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let prev1 = if ply >= 1 { self.prev_moves[ply - 1] } else { 0 };
        let prev2 = if ply >= 2 { self.prev_moves[ply - 2] } else { 0 };
        let p1_from = (prev1 & 63) as usize;
        let p1_to = ((prev1 >> 6) & 63) as usize;
        let p2_to = ((prev2 >> 6) & 63) as usize;
        let cm = if prev1 != 0 {
            self.countermoves[p1_from][p1_to]
        } else {
            0
        };

        let mut scores = [0i32; 256];
        for i in 0..len {
            scores[i] = self.order_score(&moves[i], tt_move, cm, p1_to, p2_to, ply);
        }

        let orig_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = 0u16;
        let mut best_was_quiet = false;
        let mut quiets_tried = [(0u16, 0u8, 0u8); 64];
        let mut quiets_len = 0usize;
        let mut searched = 0usize;
        self.hashes.push(key);

        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            let m = moves[i].clone();
            let cur_code = encode(&m);
            if cur_code == self.excluded_move {
                continue;
            }
            let quiet = m.capture().is_none() && m.promotion().is_none();
            let from_u = m.from().map(usize::from).unwrap_or(0);
            let to_u = usize::from(m.to());
            let hist_val = if quiet {
                self.history[from_u][to_u] + self.cont_history[p1_to][to_u]
            } else {
                0
            };

            let mut child = pos.clone();
            child.play_unchecked(&m);
            let gives_check = child.is_check();

            if !pv_node && !in_check && !gives_check && best_score > -MATE_BOUND && !is_singular_search {
                if quiet {
                    let lmp = if improving {
                        4 + depth as usize * depth as usize
                    } else {
                        2 + depth as usize * depth as usize
                    };
                    if depth <= 4 && searched >= lmp {
                        continue;
                    }
                    let fut = if improving { 145 * depth } else { 110 * depth };
                    if depth <= 3 && static_eval + fut <= alpha {
                        continue;
                    }
                    // Quiet history pruning at shallow depths.
                    if depth <= 3 && searched >= 3 && hist_val < -2048 * depth {
                        continue;
                    }
                } else if depth <= 4 && m.promotion().is_none() && searched > 0 {
                    let cap_val = m.capture().map(|r| PIECE_VALUE[role_index(r)]).unwrap_or(0);
                    let net = cap_val + see_square(child.board(), m.to());
                    if net < -80 * depth {
                        continue;
                    }
                }
            }

            // Singular Extension + Multi-Cut for strong TT move.
            let mut extension = 0i32;
            if depth >= 8
                && ply > 0
                && !is_singular_search
                && cur_code == tt_move
                && tt_depth >= depth - 3
                && tt_flag != UPPER
                && tt_score.abs() < MATE_BOUND
            {
                let s_beta = tt_score - 2 * depth;
                let prev_excl = self.excluded_move;
                self.excluded_move = cur_code;
                let s_score = self.negamax(pos, (depth - 1) / 2, s_beta - 1, s_beta, ply, false, stop);
                self.excluded_move = prev_excl;
                if self.stopped {
                    self.hashes.pop();
                    return 0;
                }
                if s_score < s_beta {
                    extension = 1;
                } else if s_beta >= beta && !pv_node {
                    // Multi-Cut: another move also beats beta.
                    self.hashes.pop();
                    return s_beta;
                }
            }

            self.prev_moves[ply] = cur_code;
            let new_depth = depth - 1 + extension;
            let score;
            if searched == 0 {
                score = -self.negamax(&child, new_depth, -beta, -alpha, ply + 1, true, stop);
            } else {
                let mut r = 0;
                if depth >= 3 && searched >= 3 && quiet && !in_check && !gives_check {
                    r = self.lmr[(depth as usize).min(63)][searched.min(63)] as i32;
                    if pv_node {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if cur_code == cm && cm != 0 {
                        r -= 1;
                    }
                    if cur_code == self.killers[ply][0] || cur_code == self.killers[ply][1] {
                        r -= 1;
                    }
                    r -= (hist_val / 4096).clamp(-2, 2);
                    r = r.clamp(0, new_depth - 1);
                }
                let mut s = -self.negamax(&child, new_depth - r, -alpha - 1, -alpha, ply + 1, true, stop);
                if s > alpha && r > 0 {
                    s = -self.negamax(&child, new_depth, -alpha - 1, -alpha, ply + 1, true, stop);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&child, new_depth, -beta, -alpha, ply + 1, true, stop);
                }
                score = s;
            }
            searched += 1;
            if self.stopped {
                self.hashes.pop();
                return 0;
            }

            if quiet && quiets_len < 64 {
                quiets_tried[quiets_len] = (cur_code, from_u as u8, to_u as u8);
                quiets_len += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = cur_code;
                best_was_quiet = quiet;
                if score > alpha {
                    alpha = score;
                    let child_pv = std::mem::take(&mut self.pv[ply + 1]);
                    let line = &mut self.pv[ply];
                    line.clear();
                    line.push(m.clone());
                    line.extend(child_pv.iter().cloned());
                    self.pv[ply + 1] = child_pv;

                    if alpha >= beta {
                        if quiet {
                            if self.killers[ply][0] != cur_code {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = cur_code;
                            }
                            if prev1 != 0 {
                                self.countermoves[p1_from][p1_to] = cur_code;
                            }
                            let bonus = depth * depth * 16;
                            self.update_quiet_history(from_u, to_u, p1_to, p2_to, bonus);
                            for &(qc, qf, qt) in &quiets_tried[..quiets_len] {
                                if qc != cur_code {
                                    self.update_quiet_history(qf as usize, qt as usize, p1_to, p2_to, -bonus / 2);
                                }
                            }
                        } else {
                            self.update_capture_history(&m, depth * depth * 16);
                        }
                        break;
                    }
                }
            }
        }
        self.hashes.pop();

        if searched == 0 {
            return alpha;
        }

        if !is_singular_search {
            let flag = if best_score >= beta {
                LOWER
            } else if best_score > orig_alpha {
                EXACT
            } else {
                UPPER
            };
            self.tt.store(key, best_move, score_to_tt(best_score, ply), depth, flag);

            // Update Pawn Correction History on quiet/non-check reliable nodes.
            if !in_check
                && best_was_quiet
                && best_score.abs() < MATE_BOUND
                && ((flag == EXACT)
                    || (flag == LOWER && best_score > static_eval)
                    || (flag == UPPER && best_score < static_eval))
            {
                self.update_corr(pkey, pos.turn(), depth, best_score - static_eval);
            }
        }
        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn root(
        &mut self,
        pos: &Chess,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        exclude: &[Move],
        prev_best: Option<&Move>,
        stop: &AtomicBool,
    ) -> Option<(i32, Vec<Move>)> {
        self.root_depth = depth;
        let key = hash_position(pos);
        let tt_move = self.tt.probe(key).map(|e| e.0).unwrap_or(0);
        let prev_code = prev_best.map(encode).unwrap_or(0);
        let mut moves = pos.legal_moves();
        let len = moves.len();
        if len == 0 {
            return None;
        }
        let mut scores = [0i32; 256];
        for i in 0..len {
            let m = &moves[i];
            if exclude.contains(m) {
                scores[i] = i32::MIN;
            } else {
                let mut s = self.order_score(m, tt_move, 0, 0, 0, 0);
                if encode(m) == prev_code {
                    s = 30_000_000;
                }
                scores[i] = s;
            }
        }

        let mut best: Option<(i32, Vec<Move>)> = None;
        let mut searched = 0usize;
        self.hashes.push(key);
        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            if scores[i] == i32::MIN {
                break;
            }
            let m = moves[i].clone();
            let mut child = pos.clone();
            child.play_unchecked(&m);
            self.prev_moves[0] = encode(&m);
            let mut score;
            if searched == 0 {
                score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, true, stop);
            } else {
                score = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, 1, true, stop);
                if score > alpha && !self.stopped {
                    score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, true, stop);
                }
            }
            searched += 1;
            if self.stopped {
                break;
            }
            if score > alpha || best.is_none() {
                alpha = alpha.max(score);
                let mut line = vec![m];
                line.extend(self.pv[1].iter().cloned());
                best = Some((score, line));
            }
            if alpha >= beta {
                beta = INF;
            }
        }
        self.hashes.pop();
        if let Some((s, line)) = &best {
            if !self.stopped && exclude.is_empty() {
                self.tt.store(key, encode(&line[0]), *s, depth, EXACT);
            }
        }
        best
    }
}

pub struct ProEngine {
    tt: Arc<SharedTt>,
    threads: usize,
}

impl ProEngine {
    pub fn new(threads: usize, hash_mb: usize) -> Self {
        ProEngine {
            tt: Arc::new(SharedTt::new(hash_mb)),
            threads: threads.clamp(1, 16),
        }
    }

    pub fn from_shared(tt: Arc<SharedTt>, threads: usize) -> Self {
        ProEngine {
            tt,
            threads: threads.clamp(1, 16),
        }
    }

    pub fn shared_tt(&self) -> Arc<SharedTt> {
        self.tt.clone()
    }

    pub fn clear_hash(&self) {
        self.tt.clear();
    }
}

impl Analyzer for ProEngine {
    fn name(&self) -> String {
        "Rukh Pro".to_string()
    }

    fn analyze(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &Limits,
        multipv: usize,
        stop: &AtomicBool,
        on_info: &mut dyn FnMut(&SearchInfo),
    ) -> Result<Vec<PvLine>, String> {
        let legal = pos.legal_moves();
        if legal.is_empty() {
            let score = if pos.is_check() { Score::Mate(0) } else { Score::Cp(0) };
            return Ok(vec![PvLine { score, depth: 0, pv: vec![] }]);
        }

        self.tt.new_search();
        let total_nodes = Arc::new(AtomicU64::new(0));
        let start = Instant::now();
        let multipv = multipv.clamp(1, legal.len());
        let max_depth = if limits.infinite {
            64
        } else {
            limits.depth.unwrap_or(64).clamp(1, 64)
        };

        // Launch Lazy SMP helper threads sharing the atomic transposition table.
        let smp_stop = Arc::new(AtomicBool::new(false));
        let mut helpers = Vec::new();
        for t_idx in 1..self.threads {
            let tt = self.tt.clone();
            let tn = total_nodes.clone();
            let p = pos.clone();
            let hist = history.to_vec();
            let s_flag = smp_stop.clone();
            let d_ms = if limits.infinite { None } else { limits.movetime_ms };
            let h = std::thread::spawn(move || {
                let mut w = Worker::new(tt, tn);
                w.start = start;
                w.deadline_ms = d_ms;
                w.hashes = hist;
                for d in (1 + (t_idx as i32 % 2))..=max_depth as i32 {
                    if s_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = w.root(&p, d, -INF, INF, &[], None, &s_flag);
                    if w.stopped {
                        break;
                    }
                }
            });
            helpers.push(h);
        }

        let mut main = Worker::new(self.tt.clone(), total_nodes.clone());
        main.start = start;
        main.deadline_ms = if limits.infinite { None } else { limits.movetime_ms };
        main.node_limit = limits.nodes;
        main.hashes = history.to_vec();

        let mut result: Vec<PvLine> = Vec::new();
        let mut prev_score = 0i32;
        let mut last_best_code = 0u16;
        let mut stability = 0u32;

        for depth in 1..=max_depth {
            let mut iteration: Vec<PvLine> = Vec::new();
            let mut exclude: Vec<Move> = Vec::new();
            for k in 0..multipv {
                let prev = result.get(k).and_then(|l| l.pv.first());
                let (mut alpha, mut beta) = if k == 0 && depth >= 5 && prev_score.abs() < MATE_BOUND {
                    (prev_score - 22, prev_score + 22)
                } else {
                    (-INF, INF)
                };
                let mut delta = 22;
                let mut res_line = None;
                loop {
                    let Some((s, line)) = main.root(pos, depth as i32, alpha, beta, &exclude, prev, stop) else {
                        break;
                    };
                    if main.stopped {
                        break;
                    }
                    if s <= alpha && alpha > -INF {
                        alpha = (alpha - delta).max(-INF);
                        delta *= 2;
                        continue;
                    }
                    if s >= beta && beta < INF {
                        beta = (beta + delta).min(INF);
                        delta *= 2;
                        continue;
                    }
                    res_line = Some((s, line));
                    break;
                }
                let Some((s, line)) = res_line else { break };
                if k == 0 {
                    prev_score = s;
                    let code = encode(&line[0]);
                    if code == last_best_code {
                        stability = stability.saturating_add(1);
                    } else {
                        last_best_code = code;
                        stability = 0;
                    }
                }
                exclude.push(line[0].clone());
                let elapsed = start.elapsed().as_millis() as u64;
                let reported_nodes = total_nodes.load(Ordering::Relaxed).max(main.nodes);
                let info = SearchInfo {
                    depth,
                    multipv: k + 1,
                    score: to_score(s),
                    pv: line.clone(),
                    nodes: reported_nodes,
                    nps: if elapsed > 0 { reported_nodes * 1000 / elapsed } else { 0 },
                    time_ms: elapsed,
                };
                on_info(&info);
                iteration.push(PvLine { score: to_score(s), depth, pv: line });
            }
            if main.stopped {
                for (k, l) in iteration.into_iter().enumerate() {
                    if k < result.len() {
                        result[k] = l;
                    } else {
                        result.push(l);
                    }
                }
                break;
            }
            iteration.sort_by(|a, b| b.score.to_cp().cmp(&a.score.to_cp()));
            result = iteration;

            if let Some(first) = result.first() {
                if let Score::Mate(n) = first.score {
                    if n.unsigned_abs() as u32 * 2 < depth && !limits.infinite {
                        break;
                    }
                }
            }
            if let Some(soft) = limits.soft_movetime_ms {
                let factor = if stability >= 4 {
                    0.70
                } else if stability >= 2 {
                    0.85
                } else {
                    1.20
                };
                let target = (soft as f64 * factor) as u64;
                if start.elapsed().as_millis() as u64 >= target && depth >= 4 {
                    break;
                }
            } else if let Some(mt) = main.deadline_ms {
                if start.elapsed().as_millis() as u64 * 2 > mt {
                    break;
                }
            }
        }

        smp_stop.store(true, Ordering::Relaxed);
        for h in helpers {
            let _ = h.join();
        }

        if result.is_empty() {
            let m = legal[0].clone();
            result.push(PvLine {
                score: Score::Cp(evaluate_pro(pos)),
                depth: 0,
                pv: vec![m],
            });
        }
        Ok(result)
    }
}
