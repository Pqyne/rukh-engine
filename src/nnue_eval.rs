//! Optional NNUE evaluation bridge powered by `rukh-nnue`.

use std::io;
use std::path::Path;

use rukh_nnue::Nnue;
use shakmaty::Chess;

pub struct NnueEvaluator {
    net: Nnue,
}

impl NnueEvaluator {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self {
            net: Nnue::load(path)?,
        })
    }

    pub fn from_seed(seed: u64) -> Self {
        Self {
            net: Nnue::new(seed),
        }
    }

    pub fn evaluate_cp(&self, pos: &Chess) -> i32 {
        self.net.evaluate_cp(pos)
    }
}

/// Evaluate a position using NNUE if loaded, otherwise fall back to classic PeSTO eval.
pub fn eval_with_fallback(pos: &Chess, evaluator: Option<&NnueEvaluator>) -> i32 {
    match evaluator {
        Some(ev) => ev.evaluate_cp(pos),
        None => crate::eval::evaluate(pos),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnue_evaluator_and_fallback_work() {
        let pos = Chess::default();
        let fallback_score = eval_with_fallback(&pos, None);
        assert_eq!(fallback_score, crate::eval::evaluate(&pos));

        let ev = NnueEvaluator::from_seed(42);
        let nnue_score = eval_with_fallback(&pos, Some(&ev));
        assert_eq!(nnue_score, ev.evaluate_cp(&pos));
    }
}
