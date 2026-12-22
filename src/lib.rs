pub mod board;
pub mod eval;
pub mod lite;
pub mod nnue;
pub mod nnue_eval;
pub mod pro;
pub mod see;

use shakmaty::{Chess, Move};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

impl Score {
    pub fn to_cp(self) -> i32 {
        match self {
            Score::Cp(c) => c,
            Score::Mate(n) if n > 0 => 100_000 - n * 100,
            Score::Mate(n) => -100_000 - n * 100,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<u32>,
    pub movetime_ms: Option<u64>,
    pub soft_movetime_ms: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub score: Score,
    pub depth: u32,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u32,
    pub multipv: usize,
    pub score: Score,
    pub pv: Vec<Move>,
    pub nodes: u64,
    pub nps: u64,
    pub time_ms: u64,
}

pub trait Analyzer: Send {
    fn name(&self) -> String;
    fn analyze(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &Limits,
        multipv: usize,
        stop: &AtomicBool,
        on_info: &mut dyn FnMut(&SearchInfo),
    ) -> Result<Vec<PvLine>, String>;
}

pub fn hash_position(pos: &Chess) -> u64 {
    use shakmaty::zobrist::{Zobrist64, ZobristHash};
    use shakmaty::EnPassantMode;
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}
