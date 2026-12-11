//! Rukh Pro: high-strength built-in chess engine with Aspiration Windows,
//! Futility Pruning, Razoring, SEE pruning, Countermove + Gravity History,
//! King Safety, Mobility, Outposts, and Lazy SMP multi-threading.

use super::eval::{eval_white, role_index, PIECE_VALUE};
use super::lite::to_score;
use super::see::see_square;
use super::{hash_position, Analyzer, Limits, PvLine, Score, SearchInfo};
use shakmaty::{Bitboard, Chess, Color, Move, Position, Role, Square};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - 1000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 104;

const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;

#[inline]
fn encode(m: &Move) -> u16 {
    let from = m.from().map(|s| usize::from(s) as u16).unwrap_or(0);
    let to = usize::from(m.to()) as u16;
    let promo = m.promotion().map(|r| role_index(r) as u16).unwrap_or(7);
    from | (to << 6) | (promo << 12)
}

/// Lock-free atomic transposition table entry packed into 2 x u64 for Lazy SMP.
struct AtomicTtEntry {
    key: AtomicU64,
    data: AtomicU64, // mv:16 | score:16 (i16) | depth:8 (i8) | flag:8 | pad:16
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
        SharedTt { entries, mask: size - 1 }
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
        let s16 = (score.clamp(-INF, INF) as i16) as u16 as u64;
        let d8 = (depth.clamp(-1, 127) as i8) as u8 as u64;
        let data = (mv as u64) | (s16 << 16) | (d8 << 32) | ((flag as u64) << 40);
        e.data.store(data, Ordering::Relaxed);
        e.key.store(key ^ data, Ordering::Relaxed);
    }
}

/// Advanced static evaluation: PeSTO + Mobility + King Safety + Pawn Structure.
pub fn evaluate_pro(pos: &Chess) -> i32 {
    let board = pos.board();
    let mut score = eval_white(board);

    for color in [Color::White, Color::Black] {
        let sign = if color == Color::White { 1 } else { -1 };
        let ours = board.by_color(color);
        let their_pawns = board.by_color(color.other()) & board.pawns();
        let our_pawns = ours & board.pawns();

        // 1. Piece mobility (safe squares not occupied by own pieces).
        let mut mob = 0i32;
        for sq in ours & (board.knights() | board.bishops() | board.rooks() | board.queens()) {
            let att = board.attacks_from(sq) & !ours;
            mob += att.count() as i32 * 3;
        }

        // 2. King safety: pawn shield in front of king.
        let mut shield = 0i32;
        if let Some(ksq) = board.king_of(color) {
            let kf = u32::from(ksq.file());
            let kr = u32::from(ksq.rank());
            let forward = if color == Color::White { kr.saturating_add(1).min(7) } else { kr.saturating_sub(1) };
            for df in -1i32..=1 {
                if let Some(f) = kf.checked_add_signed(df).filter(|&x| x < 8) {
                    let s = Square::from_coords(shakmaty::File::new(f), shakmaty::Rank::new(forward));
                    if our_pawns.contains(s) {
                        shield += 14;
                    }
                }
            }
        }

        // 3. Doubled / isolated pawns penalty.
        let mut pawn_pen = 0i32;
        for f in 0..8u32 {
            let fm = Bitboard(0x0101_0101_0101_0101u64 << f);
            let cnt = (our_pawns & fm).count() as i32;
            if cnt > 1 {
                pawn_pen += (cnt - 1) * 14;
            }
            if cnt > 0 {
                let mut adj = 0u64;
                if f > 0 {
                    adj |= 0x0101_0101_0101_0101u64 << (f - 1);
                }
                if f < 7 {
                    adj |= 0x0101_0101_0101_0101u64 << (f + 1);
                }
                if (our_pawns & Bitboard(adj)).is_empty() {
                    pawn_pen += 12;
                }
            }
        }
        let _ = their_pawns;
        score += sign * (mob + shield - pawn_pen);
    }

    let tempo = 12;
    if pos.turn() == Color::White {
        score + tempo
    } else {
        -score + tempo
    }
}

struct Worker {
    tt: Arc<SharedTt>,
    killers: [[u16; 2]; MAX_PLY],
    history: Box<[[i32; 64]; 64]>,
    countermoves: Box<[[u16; 64]; 64]>,
    hashes: Vec<u64>,
    pv: Vec<Vec<Move>>,
    nodes: u64,
    start: Instant,
    deadline_ms: Option<u64>,
    node_limit: Option<u64>,
    stopped: bool,
    lmr: [[u8; 64]; 64],
}

impl Worker {
    fn new(tt: Arc<SharedTt>) -> Self {
        let mut lmr = [[0u8; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = 0.85 + (d as f64).ln() * (m as f64).ln() / 2.05;
                *cell = r.max(0.0) as u8;
            }
        }
        Worker {
            tt,
            killers: [[0; 2]; MAX_PLY],
            history: Box::new([[0; 64]; 64]),
            countermoves: Box::new([[0; 64]; 64]),
            hashes: Vec::with_capacity(512),
            pv: vec![Vec::new(); MAX_PLY + 1],
            nodes: 0,
            start: Instant::now(),
            deadline_ms: None,
            node_limit: None,
            stopped: false,
            lmr,
        }
    }

    #[inline]
    fn check_stop(&mut self, stop: &AtomicBool) {
        if self.nodes & 1023 == 0 {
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

    fn order_score(&self, m: &Move, tt_move: u16, cm: u16, ply: usize) -> i32 {
        let code = encode(m);
        if code == tt_move {
            return 20_000_000;
        }
        if let Some(victim) = m.capture() {
            return 2_000_000 + PIECE_VALUE[role_index(victim)] * 16 - role_index(m.role()) as i32;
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
        self.history[from][usize::from(m.to())]
    }

    fn update_history(&mut self, m: &Move, bonus: i32) {
        let from = m.from().map(usize::from).unwrap_or(0);
        let to = usize::from(m.to());
        let h = &mut self.history[from][to];
        let clamped = bonus.clamp(-16384, 16384);
        *h += clamped - (*h * clamped.abs()) / 16384;
    }

    fn qsearch(&mut self, pos: &Chess, mut alpha: i32, beta: i32, ply: usize, stop: &AtomicBool) -> i32 {
        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }
        let in_check = pos.is_check();
        if ply >= MAX_PLY - 1 {
            return evaluate_pro(pos);
        }

        let moves = if in_check {
            let m = pos.legal_moves();
            if m.is_empty() {
                return -MATE + ply as i32;
            }
            m
        } else {
            let stand = evaluate_pro(pos);
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
            pos.capture_moves()
        };

        let mut scored: Vec<(i32, Move)> = moves
            .into_iter()
            .map(|m| (self.order_score(&m, 0, 0, MAX_PLY), m))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut best = if in_check { -INF } else { alpha };
        for (_, m) in scored {
            let mut child = pos.clone();
            child.play_unchecked(&m);
            // SEE pruning in qsearch for clearly losing captures when not in check.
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
        prev_move: u16,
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
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, stop);
        }
        if ply >= MAX_PLY - 1 {
            return evaluate_pro(pos);
        }

        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }

        let mut tt_move = 0u16;
        if let Some((mv, s_raw, d, flag)) = self.tt.probe(key) {
            tt_move = mv;
            if !pv_node && d >= depth && ply > 0 {
                let s = if s_raw > MATE_BOUND {
                    s_raw - ply as i32
                } else if s_raw < -MATE_BOUND {
                    s_raw + ply as i32
                } else {
                    s_raw
                };
                match flag {
                    EXACT => return s,
                    LOWER if s >= beta => return s,
                    UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        // Internal Iterative Reduction (IIR).
        if depth >= 4 && tt_move == 0 {
            depth -= 1;
        }

        let static_eval = if in_check { -INF } else { evaluate_pro(pos) };

        if !pv_node && !in_check && ply > 0 {
            // Razoring at depth 1-2.
            if depth <= 2 && static_eval + 260 * depth < alpha {
                let q = self.qsearch(pos, alpha, beta, ply, stop);
                if q < alpha {
                    return q;
                }
            }
            // Reverse futility pruning.
            if depth <= 7 && static_eval - 75 * depth >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }
            // Null move pruning.
            let us = pos.turn();
            let non_pawn = pos.board().by_color(us) & !(pos.board().pawns() | pos.board().kings());
            if allow_null && depth >= 3 && static_eval >= beta && non_pawn.any() {
                if let Ok(null_pos) = pos.clone().swap_turn() {
                    let r = 3 + depth / 4;
                    self.hashes.push(key);
                    let score = -self.negamax(&null_pos, depth - r, -beta, -beta + 1, ply + 1, 0, false, stop);
                    self.hashes.pop();
                    if self.stopped {
                        return 0;
                    }
                    if score >= beta && score < MATE_BOUND {
                        return score;
                    }
                }
            }
        }

        let moves = pos.legal_moves();
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let pf = (prev_move & 63) as usize;
        let pt = ((prev_move >> 6) & 63) as usize;
        let cm = if prev_move != 0 { self.countermoves[pf][pt] } else { 0 };

        let mut scored: Vec<(i32, Move)> = moves
            .into_iter()
            .map(|m| (self.order_score(&m, tt_move, cm, ply), m))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let orig_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = 0u16;
        let mut quiets_tried: Vec<Move> = Vec::new();
        self.hashes.push(key);

        for (i, (_, m)) in scored.iter().enumerate() {
            let quiet = m.capture().is_none() && m.promotion().is_none();
            let mut child = pos.clone();
            child.play_unchecked(m);
            let gives_check = child.is_check();

            if !pv_node && !in_check && quiet && !gives_check && best_score > -MATE_BOUND {
                // Late move pruning.
                if depth <= 4 && i >= 3 + depth as usize * depth as usize {
                    continue;
                }
                // Futility pruning.
                if depth <= 3 && static_eval + 130 * depth <= alpha {
                    continue;
                }
            }

            let cur_code = encode(m);
            let score;
            if i == 0 {
                score = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, cur_code, true, stop);
            } else {
                let mut r = 0;
                if depth >= 3 && i >= 3 && quiet && !in_check && !gives_check {
                    r = self.lmr[(depth as usize).min(63)][i.min(63)] as i32;
                    if pv_node {
                        r -= 1;
                    }
                    r = r.clamp(0, depth - 2);
                }
                let mut s = -self.negamax(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, cur_code, true, stop);
                if s > alpha && r > 0 {
                    s = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, ply + 1, cur_code, true, stop);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, cur_code, true, stop);
                }
                score = s;
            }
            if self.stopped {
                self.hashes.pop();
                return 0;
            }

            if quiet {
                quiets_tried.push(m.clone());
            }

            if score > best_score {
                best_score = score;
                best_move = cur_code;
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
                            if prev_move != 0 {
                                self.countermoves[pf][pt] = cur_code;
                            }
                            let bonus = depth * depth * 16;
                            self.update_history(m, bonus);
                            for qm in &quiets_tried {
                                if encode(qm) != cur_code {
                                    self.update_history(qm, -bonus / 2);
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
        self.hashes.pop();

        let flag = if best_score >= beta {
            LOWER
        } else if best_score > orig_alpha {
            EXACT
        } else {
            UPPER
        };
        let tt_s = if best_score > MATE_BOUND {
            best_score + ply as i32
        } else if best_score < -MATE_BOUND {
            best_score - ply as i32
        } else {
            best_score
        };
        self.tt.store(key, best_move, tt_s, depth, flag);
        best_score
    }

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
        let key = hash_position(pos);
        let tt_move = self.tt.probe(key).map(|e| e.0).unwrap_or(0);
        let prev_code = prev_best.map(encode).unwrap_or(0);
        let mut scored: Vec<(i32, Move)> = pos
            .legal_moves()
            .into_iter()
            .filter(|m| !exclude.contains(m))
            .map(|m| {
                let mut s = self.order_score(&m, tt_move, 0, 0);
                if encode(&m) == prev_code {
                    s = 30_000_000;
                }
                (s, m)
            })
            .collect();
        if scored.is_empty() {
            return None;
        }
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut best: Option<(i32, Vec<Move>)> = None;
        self.hashes.push(key);
        for (i, (_, m)) in scored.iter().enumerate() {
            let mut child = pos.clone();
            child.play_unchecked(m);
            let cur_code = encode(m);
            let mut score;
            if i == 0 {
                score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, cur_code, true, stop);
            } else {
                score = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, 1, cur_code, true, stop);
                if score > alpha && !self.stopped {
                    score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, cur_code, true, stop);
                }
            }
            if self.stopped {
                break;
            }
            if score > alpha || best.is_none() {
                alpha = alpha.max(score);
                let mut line = vec![m.clone()];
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
            let p = pos.clone();
            let hist = history.to_vec();
            let s_flag = smp_stop.clone();
            let d_ms = if limits.infinite { None } else { limits.movetime_ms };
            let h = std::thread::spawn(move || {
                let mut w = Worker::new(tt);
                w.start = Instant::now();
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

        let mut main = Worker::new(self.tt.clone());
        main.start = start;
        main.deadline_ms = if limits.infinite { None } else { limits.movetime_ms };
        main.node_limit = limits.nodes;
        main.hashes = history.to_vec();

        let mut result: Vec<PvLine> = Vec::new();
        let mut prev_score = 0i32;

        for depth in 1..=max_depth {
            let mut iteration: Vec<PvLine> = Vec::new();
            let mut exclude: Vec<Move> = Vec::new();
            for k in 0..multipv {
                let prev = result.get(k).and_then(|l| l.pv.first());
                // Aspiration windows for primary line from depth >= 5.
                let (mut alpha, mut beta) = if k == 0 && depth >= 5 && prev_score.abs() < MATE_BOUND {
                    (prev_score - 30, prev_score + 30)
                } else {
                    (-INF, INF)
                };
                let mut delta = 30;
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
                }
                exclude.push(line[0].clone());
                let elapsed = start.elapsed().as_millis() as u64;
                let info = SearchInfo {
                    depth,
                    multipv: k + 1,
                    score: to_score(s),
                    pv: line.clone(),
                    nodes: main.nodes,
                    nps: if elapsed > 0 { main.nodes * 1000 / elapsed } else { 0 },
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
            if let Some(mt) = main.deadline_ms {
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
