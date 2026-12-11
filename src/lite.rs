//! Rukh Lite: a compact alpha-beta engine built on shakmaty move generation.
//! Iterative deepening, PVS, transposition table, null move pruning, late move
//! reductions, reverse futility pruning, killer/history ordering, quiescence.
//! Designed to give useful analysis instantly on any machine without downloads.

use super::eval::{evaluate, role_index, PIECE_VALUE};
use super::{hash_position, Analyzer, Limits, PvLine, Score, SearchInfo};
use shakmaty::{Chess, Color, Move, Position, Role};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - 1000;
const INF: i32 = 32_000;
const MAX_PLY: usize = 96;

#[derive(Clone, Copy, Default)]
struct TtEntry {
    key: u64,
    mv: u16,
    score: i16,
    depth: i8,
    flag: u8, // 0 empty, 1 exact, 2 lower, 3 upper
}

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

fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND {
        s + ply as i32
    } else if s < -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s > MATE_BOUND {
        s - ply as i32
    } else if s < -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

pub fn to_score(s: i32) -> Score {
    if s > MATE_BOUND {
        Score::Mate((MATE - s + 1) / 2)
    } else if s < -MATE_BOUND {
        Score::Mate(-((MATE + s) / 2))
    } else {
        Score::Cp(s)
    }
}

pub struct LiteEngine {
    tt: Vec<TtEntry>,
    tt_mask: usize,
    killers: [[u16; 2]; MAX_PLY],
    history: Box<[[i32; 64]; 64]>,
    hashes: Vec<u64>,
    pv: Vec<Vec<Move>>,
    nodes: u64,
    start: Instant,
    deadline_ms: Option<u64>,
    node_limit: Option<u64>,
    stopped: bool,
    lmr: [[u8; 64]; 64],
    seldepth: usize,
}

impl LiteEngine {
    pub fn new(hash_mb: usize) -> Self {
        let entry_size = std::mem::size_of::<TtEntry>();
        let wanted = (hash_mb.max(1) * 1024 * 1024) / entry_size;
        let mut size = 1usize;
        while size * 2 <= wanted {
            size *= 2;
        }
        let mut lmr = [[0u8; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
                *cell = r.max(0.0) as u8;
            }
        }
        LiteEngine {
            tt: vec![TtEntry::default(); size],
            tt_mask: size - 1,
            killers: [[0; 2]; MAX_PLY],
            history: Box::new([[0; 64]; 64]),
            hashes: Vec::with_capacity(512),
            pv: vec![Vec::new(); MAX_PLY + 1],
            nodes: 0,
            start: Instant::now(),
            deadline_ms: None,
            node_limit: None,
            stopped: false,
            lmr,
            seldepth: 0,
        }
    }

    pub fn clear(&mut self) {
        for e in self.tt.iter_mut() {
            *e = TtEntry::default();
        }
        self.history = Box::new([[0; 64]; 64]);
    }

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<TtEntry> {
        let e = self.tt[(key as usize) & self.tt_mask];
        if e.flag != 0 && e.key == key {
            Some(e)
        } else {
            None
        }
    }

    #[inline]
    fn tt_store(&mut self, key: u64, mv: u16, score: i32, depth: i32, flag: u8, ply: usize) {
        let idx = (key as usize) & self.tt_mask;
        let e = &mut self.tt[idx];
        if e.key != key || depth as i8 >= e.depth || flag == EXACT {
            *e = TtEntry {
                key,
                mv: if mv != 0 || e.key != key { mv } else { e.mv },
                score: score_to_tt(score, ply).clamp(-INF, INF) as i16,
                depth: depth.clamp(-1, 127) as i8,
                flag,
            };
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
        // hashes[n - k] is the position k plies ago; same side to move every 2 plies.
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

    fn order_score(&self, m: &Move, tt_move: u16, ply: usize) -> i32 {
        let code = encode(m);
        if code == tt_move {
            return 10_000_000;
        }
        if let Some(victim) = m.capture() {
            let attacker = m.role();
            return 1_000_000 + PIECE_VALUE[role_index(victim)] * 10 - role_index(attacker) as i32;
        }
        if m.promotion() == Some(Role::Queen) {
            return 900_000;
        }
        if ply < MAX_PLY {
            if self.killers[ply][0] == code {
                return 800_000;
            }
            if self.killers[ply][1] == code {
                return 700_000;
            }
        }
        let from = m.from().map(usize::from).unwrap_or(0);
        self.history[from][usize::from(m.to())]
    }

    fn qsearch(&mut self, pos: &Chess, mut alpha: i32, beta: i32, ply: usize, stop: &AtomicBool) -> i32 {
        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        let in_check = pos.is_check();
        if ply >= MAX_PLY - 1 {
            return evaluate(pos);
        }

        let moves = if in_check {
            let m = pos.legal_moves();
            if m.is_empty() {
                return -MATE + ply as i32;
            }
            m
        } else {
            let stand = evaluate(pos);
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
            .map(|m| (self.order_score(&m, 0, MAX_PLY), m))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut best = if in_check { -INF } else { alpha };
        for (_, m) in scored {
            let mut child = pos.clone();
            child.play_unchecked(&m);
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
            // Mate distance pruning.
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
            return evaluate(pos);
        }

        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }

        let mut tt_move = 0u16;
        if let Some(e) = self.tt_probe(key) {
            tt_move = e.mv;
            if !pv_node && e.depth as i32 >= depth && ply > 0 {
                let s = score_from_tt(e.score as i32, ply);
                match e.flag {
                    EXACT => return s,
                    LOWER if s >= beta => return s,
                    UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check { -INF } else { evaluate(pos) };

        if !pv_node && !in_check && ply > 0 {
            // Reverse futility pruning.
            if depth <= 6 && static_eval - 85 * depth >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }
            // Null move pruning.
            let us = pos.turn();
            let non_pawn = pos.board().by_color(us)
                & !(pos.board().pawns() | pos.board().kings());
            if allow_null && depth >= 3 && static_eval >= beta && non_pawn.any() {
                if let Ok(null_pos) = pos.clone().swap_turn() {
                    let r = 3 + depth / 4;
                    self.hashes.push(key);
                    let score = -self.negamax(&null_pos, depth - r, -beta, -beta + 1, ply + 1, false, stop);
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

        let mut scored: Vec<(i32, Move)> = moves
            .into_iter()
            .map(|m| (self.order_score(&m, tt_move, ply), m))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let orig_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = 0u16;
        self.hashes.push(key);

        for (i, (_, m)) in scored.iter().enumerate() {
            let quiet = m.capture().is_none() && m.promotion().is_none();
            let mut child = pos.clone();
            child.play_unchecked(m);
            let gives_check = child.is_check();

            // Late move pruning for quiet moves at shallow depth.
            if !pv_node && !in_check && quiet && !gives_check && depth <= 3 && i >= 4 + depth as usize * 4
                && best_score > -MATE_BOUND
            {
                continue;
            }

            let score;
            if i == 0 {
                score = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, true, stop);
            } else {
                let mut r = 0;
                if depth >= 3 && i >= 3 && quiet && !in_check && !gives_check {
                    r = self.lmr[(depth as usize).min(63)][i.min(63)] as i32;
                    if pv_node {
                        r -= 1;
                    }
                    r = r.clamp(0, depth - 2);
                }
                let mut s = -self.negamax(&child, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true, stop);
                if s > alpha && r > 0 {
                    s = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, ply + 1, true, stop);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(&child, depth - 1, -beta, -alpha, ply + 1, true, stop);
                }
                score = s;
            }
            if self.stopped {
                self.hashes.pop();
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = encode(m);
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
                            let code = encode(m);
                            if self.killers[ply][0] != code {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = code;
                            }
                            let from = m.from().map(usize::from).unwrap_or(0);
                            let h = &mut self.history[from][usize::from(m.to())];
                            *h = (*h + depth * depth).min(600_000);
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
        self.tt_store(key, best_move, best_score, depth, flag, ply);
        best_score
    }

    /// Root search with an exclusion list (used for MultiPV).
    fn root(&mut self, pos: &Chess, depth: i32, exclude: &[Move], prev_best: Option<&Move>, stop: &AtomicBool) -> Option<(i32, Vec<Move>)> {
        let key = hash_position(pos);
        let tt_move = self.tt_probe(key).map(|e| e.mv).unwrap_or(0);
        let prev_code = prev_best.map(encode).unwrap_or(0);
        let mut scored: Vec<(i32, Move)> = pos
            .legal_moves()
            .into_iter()
            .filter(|m| !exclude.contains(m))
            .map(|m| {
                let mut s = self.order_score(&m, tt_move, 0);
                if encode(&m) == prev_code {
                    s = 20_000_000;
                }
                (s, m)
            })
            .collect();
        if scored.is_empty() {
            return None;
        }
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut alpha = -INF;
        let beta = INF;
        let mut best: Option<(i32, Vec<Move>)> = None;
        self.hashes.push(key);
        for (i, (_, m)) in scored.iter().enumerate() {
            let mut child = pos.clone();
            child.play_unchecked(m);
            let mut score;
            if i == 0 {
                score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, true, stop);
            } else {
                score = -self.negamax(&child, depth - 1, -alpha - 1, -alpha, 1, true, stop);
                if score > alpha && !self.stopped {
                    score = -self.negamax(&child, depth - 1, -beta, -alpha, 1, true, stop);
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
        }
        self.hashes.pop();
        if let Some((s, line)) = &best {
            if !self.stopped && exclude.is_empty() {
                self.tt_store(key, encode(&line[0]), *s, depth, EXACT, 0);
            }
        }
        best
    }

    pub fn search(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &Limits,
        multipv: usize,
        stop: &AtomicBool,
        on_info: &mut dyn FnMut(&SearchInfo),
    ) -> Vec<PvLine> {
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.deadline_ms = if limits.infinite { None } else { limits.movetime_ms };
        self.node_limit = limits.nodes;
        self.killers = [[0; 2]; MAX_PLY];
        for row in self.history.iter_mut() {
            for h in row.iter_mut() {
                *h /= 8;
            }
        }
        self.hashes.clear();
        self.hashes.extend_from_slice(history);

        let legal = pos.legal_moves();
        if legal.is_empty() {
            let score = if pos.is_check() { Score::Mate(0) } else { Score::Cp(0) };
            return vec![PvLine { score, depth: 0, pv: vec![] }];
        }
        let multipv = multipv.clamp(1, legal.len());
        let max_depth = if limits.infinite {
            64
        } else {
            limits.depth.unwrap_or(64).clamp(1, 64)
        };

        let mut result: Vec<PvLine> = Vec::new();
        for depth in 1..=max_depth {
            let mut iteration: Vec<PvLine> = Vec::new();
            let mut exclude: Vec<Move> = Vec::new();
            for k in 0..multipv {
                self.seldepth = 0;
                let prev = result.get(k).and_then(|l| l.pv.first());
                let Some((s, line)) = self.root(pos, depth as i32, &exclude, prev, stop) else {
                    break;
                };
                if self.stopped {
                    break;
                }
                exclude.push(line[0].clone());
                let elapsed = self.start.elapsed().as_millis() as u64;
                let info = SearchInfo {
                    depth,
                    multipv: k + 1,
                    score: to_score(s),
                    pv: line.clone(),
                    nodes: self.nodes,
                    nps: if elapsed > 0 { self.nodes * 1000 / elapsed } else { 0 },
                    time_ms: elapsed,
                };
                on_info(&info);
                iteration.push(PvLine { score: to_score(s), depth, pv: line });
            }
            if self.stopped {
                // Keep the completed lines from this iteration when they improve on older ones.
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

            // Found forced mate: no need to search deeper.
            if let Some(first) = result.first() {
                if let Score::Mate(n) = first.score {
                    if n.unsigned_abs() as u32 * 2 < depth && !limits.infinite {
                        break;
                    }
                }
            }
            // Time management: do not start an iteration we cannot finish.
            if let Some(mt) = self.deadline_ms {
                if self.start.elapsed().as_millis() as u64 * 2 > mt {
                    break;
                }
            }
        }
        if result.is_empty() {
            // Stopped before depth 1 finished: fall back to the first legal move.
            let m = legal[0].clone();
            result.push(PvLine { score: Score::Cp(evaluate(pos)), depth: 0, pv: vec![m] });
        }
        result
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }
}

impl Analyzer for LiteEngine {
    fn name(&self) -> String {
        "Rukh Lite".to_string()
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
        Ok(self.search(pos, history, limits, multipv, stop, on_info))
    }
}

/// Quick helper: color of the side that benefits from a positive score.
pub fn side_name(c: Color) -> &'static str {
    match c {
        Color::White => "White",
        Color::Black => "Black",
    }
}
