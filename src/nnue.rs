//! Quantized NNUE evaluation core for Rukh Engine.
//!
//! Architecture: `(768 -> HIDDEN) x 2 -> 1` with ClippedReLU activation.
//! Weights are stored as `i16` / `i32` so the accumulator updates cleanly in O(1)
//! without floating-point math during search. Supports loading trained weights
//! from a raw little-endian binary blob.

use crate::board::FastBoard;

pub const INPUT_SIZE: usize = 768; // 2 colors * 6 roles * 64 squares
pub const HIDDEN_SIZE: usize = 128;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

/// Feature index for a piece from a given perspective (`0 = White, 1 = Black`).
#[inline]
pub fn feature_index(perspective: usize, color: usize, role: usize, sq: usize) -> usize {
    let rel_color = if perspective == 0 { color } else { color ^ 1 };
    let rel_sq = if perspective == 0 { sq } else { sq ^ 56 };
    rel_color * 384 + role * 64 + rel_sq
}

/// Quantized NNUE network weights.
pub struct NnueNet {
    pub ft_weights: Box<[[i16; HIDDEN_SIZE]; INPUT_SIZE]>,
    pub ft_bias: [i16; HIDDEN_SIZE],
    pub out_weights: [i16; HIDDEN_SIZE * 2],
    pub out_bias: i32,
}

impl Default for NnueNet {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl NnueNet {
    pub fn zeroed() -> Self {
        Self {
            ft_weights: Box::new([[0i16; HIDDEN_SIZE]; INPUT_SIZE]),
            ft_bias: [0i16; HIDDEN_SIZE],
            out_weights: [0i16; HIDDEN_SIZE * 2],
            out_bias: 0,
        }
    }

    /// Loads quantized weights from a raw little-endian binary file produced by a trainer.
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        let ft_w_bytes = INPUT_SIZE * HIDDEN_SIZE * 2;
        let ft_b_bytes = HIDDEN_SIZE * 2;
        let out_w_bytes = HIDDEN_SIZE * 2 * 2;
        let out_b_bytes = 4;
        if data.len() < ft_w_bytes + ft_b_bytes + out_w_bytes + out_b_bytes {
            return None;
        }
        let mut net = Self::zeroed();
        let mut off = 0usize;
        for row in net.ft_weights.iter_mut() {
            for w in row.iter_mut() {
                *w = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }
        for b in net.ft_bias.iter_mut() {
            *b = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }
        for w in net.out_weights.iter_mut() {
            *w = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }
        net.out_bias = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        Some(net)
    }
}

/// Dual-perspective NNUE accumulator (`[White, Black]`).
#[derive(Clone)]
pub struct Accumulator {
    pub vals: [[i16; HIDDEN_SIZE]; 2],
}

impl Accumulator {
    pub fn new(net: &NnueNet) -> Self {
        Self {
            vals: [net.ft_bias, net.ft_bias],
        }
    }

    #[inline]
    pub fn add_feature(&mut self, net: &NnueNet, perspective: usize, idx: usize) {
        let row = &net.ft_weights[idx];
        let acc = &mut self.vals[perspective];
        for i in 0..HIDDEN_SIZE {
            acc[i] = acc[i].saturating_add(row[i]);
        }
    }

    #[inline]
    pub fn sub_feature(&mut self, net: &NnueNet, perspective: usize, idx: usize) {
        let row = &net.ft_weights[idx];
        let acc = &mut self.vals[perspective];
        for i in 0..HIDDEN_SIZE {
            acc[i] = acc[i].saturating_sub(row[i]);
        }
    }

    /// Recomputes both accumulators from scratch for the given board.
    pub fn refresh(&mut self, net: &NnueNet, board: &FastBoard) {
        self.vals[0] = net.ft_bias;
        self.vals[1] = net.ft_bias;
        for color in 0..2 {
            for role in 0..6 {
                let mut bb = board.by_color[color] & board.by_role[role];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let w_idx = feature_index(0, color, role, sq);
                    let b_idx = feature_index(1, color, role, sq);
                    self.add_feature(net, 0, w_idx);
                    self.add_feature(net, 1, b_idx);
                }
            }
        }
    }

    /// Evaluates the position from `turn`'s perspective (`0 = White, 1 = Black`).
    #[inline]
    pub fn evaluate(&self, net: &NnueNet, turn: usize) -> i32 {
        let us = &self.vals[turn];
        let them = &self.vals[turn ^ 1];
        let mut sum: i32 = 0;
        for i in 0..HIDDEN_SIZE {
            let u = (us[i] as i32).clamp(0, QA);
            let t = (them[i] as i32).clamp(0, QA);
            sum += u * (net.out_weights[i] as i32);
            sum += t * (net.out_weights[HIDDEN_SIZE + i] as i32);
        }
        let raw = sum / QA + net.out_bias;
        (raw * SCALE) / (QA * QB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Chess;

    #[test]
    fn nnue_refresh_and_eval_zeroed_is_symmetric() {
        let net = NnueNet::zeroed();
        let board = FastBoard::from_shakmaty(&Chess::default());
        let mut acc = Accumulator::new(&net);
        acc.refresh(&net, &board);
        assert_eq!(acc.evaluate(&net, 0), 0);
        assert_eq!(acc.evaluate(&net, 1), 0);
    }
}
