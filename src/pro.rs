//! Rukh Pro 2.0: FastBoard zero-allocation engine core:
//! - Internal Bitboards + Mailbox `FastBoard` with O(1) make/unmake
//! - Incremental Zobrist hash & pawn hash (no full re-hash per node)
//! - Zero heap allocation search: stack move arrays, partial selection sort, flat PV table
//! - Lock-free SharedTt with generation (age) and depth-preferred replacement
//! - Lazy SMP multi-threading with aggregated node counts
//! - Pawn Hash Table, Pawn Correction History, Aspiration Windows
//! - Improving flag, Razoring, RFP, Futility, NMP + Verification, LMR, IIR
//! - 1-ply & 2-ply Continuation History, Capture History, Countermove & Gravity History

use super::board::{piece_role, FastBoard, FastMove, EMPTY};
use super::eval::PIECE_VALUE;
use super::lite::to_score;
use super::{Analyzer, Limits, PvLine, Score, SearchInfo};
use shakmaty::{attacks, Bitboard, Chess, Move, Position, Square};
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

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];

#[rustfmt::skip]
const MG_PAWN: [i32; 64] = [
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
];
#[rustfmt::skip]
const EG_PAWN: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
];
#[rustfmt::skip]
const MG_KNIGHT: [i32; 64] = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
];
#[rustfmt::skip]
const EG_KNIGHT: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];
#[rustfmt::skip]
const MG_BISHOP: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];
#[rustfmt::skip]
const EG_BISHOP: [i32; 64] = [
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
];
#[rustfmt::skip]
const MG_ROOK: [i32; 64] = [
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
];
#[rustfmt::skip]
const EG_ROOK: [i32; 64] = [
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
];
#[rustfmt::skip]
const MG_QUEEN: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];
#[rustfmt::skip]
const EG_QUEEN: [i32; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];
#[rustfmt::skip]
const MG_KING: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];
#[rustfmt::skip]
const EG_KING: [i32; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

const MG_TABLES: [&[i32; 64]; 6] = [&MG_PAWN, &MG_KNIGHT, &MG_BISHOP, &MG_ROOK, &MG_QUEEN, &MG_KING];
const EG_TABLES: [&[i32; 64]; 6] = [&EG_PAWN, &EG_KNIGHT, &EG_BISHOP, &EG_ROOK, &EG_QUEEN, &EG_KING];
const PASSED_MG: [i32; 8] = [0, 2, 5, 10, 20, 35, 60, 0];
const PASSED_EG: [i32; 8] = [0, 10, 17, 25, 45, 75, 120, 0];

#[inline]
fn file_bb(f: usize) -> u64 {
    0x0101_0101_0101_0101u64 << f
}

#[inline]
fn passed_mask(sq: usize, color: usize) -> u64 {
    let f = sq & 7;
    let r = sq >> 3;
    let mut files = file_bb(f);
    if f > 0 {
        files |= file_bb(f - 1);
    }
    if f < 7 {
        files |= file_bb(f + 1);
    }
    let ahead = if color == 0 {
        if r >= 7 { 0 } else { !0u64 << (8 * (r + 1)) }
    } else if r == 0 {
        0
    } else {
        !0u64 >> (8 * (8 - r))
    };
    files & ahead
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
        self.generation.store(g.wrapping_add(1).max(1), Ordering::Relaxed);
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
    mg: i16,
    eg: i16,
}

fn eval_pawns(b: &FastBoard) -> (i32, i32) {
    let mut mg = 0i32;
    let mut eg = 0i32;
    for color in 0..2 {
        let sign = if color == 0 { 1 } else { -1 };
        let ours = b.by_color[color] & b.by_role[0];
        let theirs = b.by_color[color ^ 1] & b.by_role[0];
        let mut p = ours;
        while p != 0 {
            let sq = p.trailing_zeros() as usize;
            p &= p - 1;
            if (passed_mask(sq, color) & theirs) == 0 {
                let rel = if color == 0 { sq >> 3 } else { 7 - (sq >> 3) };
                mg += sign * PASSED_MG[rel];
                eg += sign * PASSED_EG[rel];
            }
        }
        for f in 0..8 {
            let fm = file_bb(f);
            let cnt = (ours & fm).count_ones() as i32;
            if cnt > 1 {
                mg -= sign * (cnt - 1) * 10;
                eg -= sign * (cnt - 1) * 16;
            }
            if cnt > 0 {
                let mut adj = 0u64;
                if f > 0 {
                    adj |= file_bb(f - 1);
                }
                if f < 7 {
                    adj |= file_bb(f + 1);
                }
                if (ours & adj) == 0 {
                    mg -= sign * 12;
                    eg -= sign * 14;
                }
            }
        }
    }
    (mg, eg)
}

#[inline]
fn eval_fast(b: &FastBoard, pawn_tt: &mut [PawnTtEntry]) -> i32 {
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0i32;
    let occ = Bitboard(b.occupied());

    // King squares and attack zones for king safety
    let king_sq = [
        (b.by_color[0] & b.by_role[5]).trailing_zeros().min(63) as usize,
        (b.by_color[1] & b.by_role[5]).trailing_zeros().min(63) as usize,
    ];
    let king_zone = [
        attacks::king_attacks(Square::new(king_sq[0] as u32)).0 | (1u64 << king_sq[0]),
        attacks::king_attacks(Square::new(king_sq[1] as u32)).0 | (1u64 << king_sq[1]),
    ];
    let mut atk_count = [0i32; 2];
    let mut atk_weight = [0i32; 2];

    for color in 0..2 {
        let ours = b.by_color[color];
        let opp = color ^ 1;
        let opp_zone = king_zone[opp];
        let our_pawns = ours & b.by_role[0];
        let their_pawns = b.by_color[opp] & b.by_role[0];
        let sq_color_pawns_mask = !our_pawns;

        for role in 0..6 {
            let mut bb = ours & b.by_role[role];
            while bb != 0 {
                let s = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let idx = if color == 0 { s ^ 56 } else { s };
                mg[color] += MG_VALUE[role] + MG_TABLES[role][idx];
                eg[color] += EG_VALUE[role] + EG_TABLES[role][idx];
                phase += PHASE_INC[role];

                if role == 1 {
                    let atk = attacks::knight_attacks(Square::new(s as u32)).0;
                    let mob = (atk & !ours).count_ones() as i32;
                    mg[color] += (mob - 4) * 4;
                    eg[color] += (mob - 4) * 4;
                    if (atk & opp_zone) != 0 {
                        atk_count[color] += 1;
                        atk_weight[color] += 2;
                    }
                    // Knight outpost bonus
                    let r = s >> 3;
                    let f = s & 7;
                    let is_outpost_rank = if color == 0 { (3..=5).contains(&r) } else { (2..=4).contains(&r) };
                    if is_outpost_rank {
                        let pawn_support = if color == 0 {
                            (r > 0 && f > 0 && (our_pawns & (1u64 << ((r - 1) * 8 + f - 1))) != 0)
                                || (r > 0 && f < 7 && (our_pawns & (1u64 << ((r - 1) * 8 + f + 1))) != 0)
                        } else {
                            (r < 7 && f > 0 && (our_pawns & (1u64 << ((r + 1) * 8 + f - 1))) != 0)
                                || (r < 7 && f < 7 && (our_pawns & (1u64 << ((r + 1) * 8 + f + 1))) != 0)
                        };
                        if pawn_support {
                            mg[color] += 18;
                            eg[color] += 10;
                        }
                    }
                } else if role == 2 {
                    let atk = attacks::bishop_attacks(Square::new(s as u32), occ).0;
                    let mob = (atk & !ours).count_ones() as i32;
                    mg[color] += (mob - 6) * 4;
                    eg[color] += (mob - 6) * 4;
                    if (atk & opp_zone) != 0 {
                        atk_count[color] += 1;
                        atk_weight[color] += 2;
                    }
                } else if role == 3 {
                    let atk = attacks::rook_attacks(Square::new(s as u32), occ).0;
                    let mob = (atk & !ours & sq_color_pawns_mask).count_ones() as i32;
                    mg[color] += (mob - 7) * 2;
                    eg[color] += (mob - 7) * 3;
                    if (atk & opp_zone) != 0 {
                        atk_count[color] += 1;
                        atk_weight[color] += 3;
                    }
                    let f = s & 7;
                    let fm = file_bb(f);
                    if (fm & our_pawns) == 0 {
                        if (fm & their_pawns) == 0 {
                            mg[color] += 25;
                            eg[color] += 10;
                        } else {
                            mg[color] += 12;
                            eg[color] += 6;
                        }
                    }
                    let seventh = if color == 0 { 6 } else { 1 };
                    if (s >> 3) == seventh {
                        mg[color] += 18;
                        eg[color] += 20;
                    }
                } else if role == 4 {
                    let atk = attacks::queen_attacks(Square::new(s as u32), occ).0;
                    let mob = (atk & !ours).count_ones() as i32;
                    mg[color] += (mob - 14) * 1;
                    eg[color] += (mob - 14) * 2;
                    if (atk & opp_zone) != 0 {
                        atk_count[color] += 1;
                        atk_weight[color] += 5;
                    }
                }
            }
        }
        if (ours & b.by_role[2]).count_ones() >= 2 {
            mg[color] += 30;
            eg[color] += 50;
        }
        // Simple king pawn shield (mg only)
        let ks = king_sq[color];
        let kf = ks & 7;
        let kr = ks >> 3;
        let shield_rank = if color == 0 {
            if kr == 0 { Some(1) } else { None }
        } else if kr == 7 {
            Some(6)
        } else {
            None
        };
        if let Some(sr) = shield_rank {
            let f_lo = kf.saturating_sub(1);
            let f_hi = (kf + 1).min(7);
            for f in f_lo..=f_hi {
                if (our_pawns & (1u64 << (sr * 8 + f))) != 0 {
                    mg[color] += 14;
                }
            }
        }
    }

    // Apply king attack zone danger (mg weighted)
    for color in 0..2 {
        if atk_count[color] >= 2 {
            let danger = (atk_weight[color] * atk_count[color] * 3).min(250);
            mg[color] += danger;
        }
    }

    // Cached pawn structure & passed pawns.
    let pkey = b.pawn_hash;
    let pidx = (pkey as usize) & (PAWN_TT_SIZE - 1);
    let (pmg, peg) = if pawn_tt[pidx].key == pkey && pkey != 0 {
        (pawn_tt[pidx].mg as i32, pawn_tt[pidx].eg as i32)
    } else {
        let (m, e) = eval_pawns(b);
        pawn_tt[pidx] = PawnTtEntry {
            key: pkey,
            mg: m.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            eg: e.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        };
        (m, e)
    };

    let mg_score = (mg[0] - mg[1]) + pmg;
    let eg_score = (eg[0] - eg[1]) + peg;
    let mg_phase = phase.min(24);
    let eg_phase = 24 - mg_phase;
    let white_score = (mg_score * mg_phase + eg_score * eg_phase) / 24;
    let tempo = 12;
    if b.turn == 0 {
        white_score + tempo
    } else {
        -white_score + tempo
    }
}

/// Partial selection sort: moves highest-scoring item in `[idx..len]` to `idx`.
#[inline]
fn pick_best(moves: &mut [FastMove], scores: &mut [i32], idx: usize) {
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
    pv_table: Box<[[FastMove; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    hashes: [u64; 1024],
    hash_len: usize,
    nodes: u64,
    total_nodes: Arc<AtomicU64>,
    start: Instant,
    deadline_ms: Option<u64>,
    node_limit: Option<u64>,
    stopped: bool,
    lmr: [[u8; 64]; 64],
    root_depth: i32,
}

impl Worker {
    fn new(tt: Arc<SharedTt>, total_nodes: Arc<AtomicU64>, history: &[u64]) -> Self {
        let mut lmr = [[0u8; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = 0.85 + (d as f64).ln() * (m as f64).ln() / 1.95;
                *cell = r.max(0.0) as u8;
            }
        }
        let mut hashes = [0u64; 1024];
        let copy_n = history.len().min(512);
        hashes[..copy_n].copy_from_slice(&history[history.len() - copy_n..]);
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
            pv_table: Box::new([[FastMove::default(); MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            hashes,
            hash_len: copy_n,
            nodes: 0,
            total_nodes,
            start: Instant::now(),
            deadline_ms: None,
            node_limit: None,
            stopped: false,
            lmr,
            root_depth: 1,
        }
    }

    #[inline]
    fn eval(&mut self, b: &FastBoard) -> i32 {
        let raw = eval_fast(b, &mut self.pawn_tt);
        let idx = ((b.pawn_hash as usize) ^ b.turn) & (CORR_SIZE - 1);
        (raw + self.pawn_corr[idx] / 16).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn update_corr(&mut self, b: &FastBoard, depth: i32, diff: i32) {
        let idx = ((b.pawn_hash as usize) ^ b.turn) & (CORR_SIZE - 1);
        let weight = (depth * depth).min(64);
        let scaled = (diff * 16).clamp(-CORR_MAX, CORR_MAX);
        let cur = self.pawn_corr[idx];
        let next = (cur * (256 - weight) + scaled * weight) / 256;
        self.pawn_corr[idx] = next.clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline]
    fn check_stop(&mut self, stop: &AtomicBool) {
        if self.nodes & 2047 == 0 {
            self.total_nodes.fetch_add(2048, Ordering::Relaxed);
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

    #[inline]
    fn is_repetition(&self, key: u64, halfmoves: u32) -> bool {
        let n = self.hash_len;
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
    fn order_score(&self, b: &FastBoard, m: FastMove, tt_move: u16, cm: u16, p1_to: usize, p2_to: usize, ply: usize) -> i32 {
        let code = m.code16();
        if code == tt_move {
            return 20_000_000;
        }
        let to = m.to();
        if m.is_capture() {
            let att_p = b.mailbox[m.from()];
            let att_i = if att_p < EMPTY { piece_role(att_p) as usize } else { 0 };
            let vic_i = if m.cap() < EMPTY { piece_role(m.cap()) as usize } else { 0 };
            return 2_000_000 + PIECE_VALUE[vic_i] * 16 - att_i as i32 + self.capture_history[att_i][to][vic_i] / 4;
        }
        if m.promo() == 4 {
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
        self.history[m.from()][to] + self.cont_history[p1_to][to] + self.cont_history[p2_to][to] / 2
    }

    #[inline]
    fn gravity_update(entry: &mut i32, bonus: i32) {
        let clamped = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
        *entry += clamped - (*entry * clamped.abs()) / HISTORY_MAX;
    }

    #[inline]
    fn update_quiet_history(&mut self, from: usize, to: usize, p1_to: usize, p2_to: usize, bonus: i32) {
        Self::gravity_update(&mut self.history[from][to], bonus);
        Self::gravity_update(&mut self.cont_history[p1_to][to], bonus);
        Self::gravity_update(&mut self.cont_history[p2_to][to], bonus / 2);
    }

    fn qsearch(&mut self, b: &mut FastBoard, mut alpha: i32, beta: i32, ply: usize, stop: &AtomicBool) -> i32 {
        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }
        let in_check = b.in_check(b.turn);
        if ply >= MAX_PLY - 1 {
            return self.eval(b);
        }

        let stand_pat = if !in_check {
            let stand = self.eval(b);
            if stand >= beta {
                return stand;
            }
            if stand > alpha {
                alpha = stand;
            }
            stand
        } else {
            -INF
        };

        let mut moves = [FastMove::default(); 256];
        let len = b.gen_moves(&mut moves, !in_check);
        if len == 0 {
            return if in_check { -MATE + ply as i32 } else { alpha };
        }
        let mut scores = [0i32; 256];
        for i in 0..len {
            scores[i] = self.order_score(b, moves[i], 0, 0, 0, 0, MAX_PLY);
        }

        let mut best = if in_check { -INF } else { alpha };
        let mut legal_any = false;
        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            let m = moves[i];
            // Delta pruning for hopeless captures in qsearch
            if !in_check && m.promo() == 0 && m.is_capture() {
                let vic_i = if m.cap() < EMPTY { piece_role(m.cap()) as usize } else { 0 };
                let cap_val = MG_VALUE[vic_i];
                if stand_pat + cap_val + 200 < alpha {
                    continue;
                }
            }
            let Some(undo) = b.make_move(m) else { continue };
            legal_any = true;
            let score = -self.qsearch(b, -beta, -alpha, ply + 1, stop);
            b.unmake_move(m, undo);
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
        if in_check && !legal_any {
            return -MATE + ply as i32;
        }
        best
    }

    fn negamax(
        &mut self,
        b: &mut FastBoard,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
        stop: &AtomicBool,
    ) -> i32 {
        self.pv_len[ply] = 0;
        let key = b.hash;
        let pv_node = beta - alpha > 1;

        if ply > 0 {
            if b.halfmoves >= 100 || b.is_insufficient_material() {
                return 0;
            }
            if self.is_repetition(key, b.halfmoves) {
                return 0;
            }
            let a = alpha.max(-MATE + ply as i32);
            let b_val = beta.min(MATE - ply as i32 - 1);
            if a >= b_val {
                return a;
            }
        }

        let in_check = b.in_check(b.turn);
        if in_check && (ply as i32) < self.root_depth * 2 {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply, stop);
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(b);
        }

        self.nodes += 1;
        self.check_stop(stop);
        if self.stopped {
            return 0;
        }

        let mut tt_move = 0u16;
        if let Some((mv, s_raw, d, flag)) = self.tt.probe(key) {
            tt_move = mv;
            let tt_score = score_from_tt(s_raw, ply);
            if !pv_node && d >= depth && ply > 0 {
                match flag {
                    EXACT => return tt_score,
                    LOWER if tt_score >= beta => return tt_score,
                    UPPER if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        if depth >= 4 && tt_move == 0 {
            depth -= 1;
        }

        let static_eval = if in_check { -INF } else { self.eval(b) };
        self.eval_stack[ply] = static_eval;
        let improving = !in_check
            && if ply >= 2 && self.eval_stack[ply - 2] != -INF {
                static_eval > self.eval_stack[ply - 2]
            } else if ply >= 4 && self.eval_stack[ply - 4] != -INF {
                static_eval > self.eval_stack[ply - 4]
            } else {
                false
            };

        if !pv_node && !in_check && ply > 0 {
            // Razoring.
            if depth <= 2 && static_eval + 260 * depth < alpha {
                let q = self.qsearch(b, alpha, beta, ply, stop);
                if q < alpha {
                    return q;
                }
            }
            // Reverse futility pruning.
            let rfp_margin = if improving { 85 * depth } else { 65 * depth };
            if depth <= 7 && static_eval - rfp_margin >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }
            // Null move pruning + verification at high depth.
            let non_pawn = b.by_color[b.turn] & !(b.by_role[0] | b.by_role[5]);
            if allow_null && depth >= 3 && static_eval >= beta && non_pawn != 0 {
                let r = 3 + depth / 4 + i32::from(!improving);
                let u = b.make_null_move();
                if self.hash_len < 1024 {
                    self.hashes[self.hash_len] = key;
                    self.hash_len += 1;
                }
                self.prev_moves[ply] = 0;
                let score = -self.negamax(b, depth - r, -beta, -beta + 1, ply + 1, false, stop);
                if self.hash_len > 0 {
                    self.hash_len -= 1;
                }
                b.unmake_null_move(u);
                if self.stopped {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    if depth >= 12 {
                        let verif = self.negamax(b, depth - r, beta - 1, beta, ply, false, stop);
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

        let mut moves = [FastMove::default(); 256];
        let len = b.gen_moves(&mut moves, false);
        let prev1 = if ply >= 1 { self.prev_moves[ply - 1] } else { 0 };
        let prev2 = if ply >= 2 { self.prev_moves[ply - 2] } else { 0 };
        let p1_from = (prev1 & 63) as usize;
        let p1_to = ((prev1 >> 6) & 63) as usize;
        let p2_to = ((prev2 >> 6) & 63) as usize;
        let cm = if prev1 != 0 { self.countermoves[p1_from][p1_to] } else { 0 };

        let mut scores = [0i32; 256];
        for i in 0..len {
            scores[i] = self.order_score(b, moves[i], tt_move, cm, p1_to, p2_to, ply);
        }

        let orig_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = 0u16;
        let mut best_was_quiet = false;
        let mut quiets_tried = [(0u16, 0u8, 0u8); 64];
        let mut quiets_len = 0usize;
        let mut searched = 0usize;

        if self.hash_len < 1024 {
            self.hashes[self.hash_len] = key;
            self.hash_len += 1;
        }

        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            let m = moves[i];
            let quiet = !m.is_capture() && !m.is_promo();
            let cur_code = m.code16();
            let from_u = m.from();
            let to_u = m.to();
            let hist_val = if quiet {
                self.history[from_u][to_u] + self.cont_history[p1_to][to_u]
            } else {
                0
            };

            let Some(undo) = b.make_move(m) else { continue };
            let gives_check = b.in_check(b.turn);

            if !pv_node && !in_check && !gives_check && best_score > -MATE_BOUND && quiet {
                let lmp = if improving {
                    4 + depth as usize * depth as usize
                } else {
                    2 + depth as usize * depth as usize
                };
                if depth <= 4 && searched >= lmp {
                    b.unmake_move(m, undo);
                    continue;
                }
                let fut = if improving { 145 * depth } else { 110 * depth };
                if depth <= 3 && static_eval + fut <= alpha {
                    b.unmake_move(m, undo);
                    continue;
                }
                if depth <= 3 && searched >= 3 && hist_val < -2048 * depth {
                    b.unmake_move(m, undo);
                    continue;
                }
            }

            self.prev_moves[ply] = cur_code;
            let new_depth = depth - 1;
            let score;
            if searched == 0 {
                score = -self.negamax(b, new_depth, -beta, -alpha, ply + 1, true, stop);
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
                let mut s = -self.negamax(b, new_depth - r, -alpha - 1, -alpha, ply + 1, true, stop);
                if s > alpha && r > 0 {
                    s = -self.negamax(b, new_depth, -alpha - 1, -alpha, ply + 1, true, stop);
                }
                if s > alpha && s < beta {
                    s = -self.negamax(b, new_depth, -beta, -alpha, ply + 1, true, stop);
                }
                score = s;
            }
            b.unmake_move(m, undo);
            searched += 1;
            if self.stopped {
                self.hash_len -= 1;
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
                    self.pv_table[ply][0] = m;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                    for k in 0..child_len {
                        self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                    }
                    self.pv_len[ply] = child_len + 1;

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
                        }
                        break;
                    }
                }
            }
        }
        self.hash_len -= 1;

        if searched == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let flag = if best_score >= beta {
            LOWER
        } else if best_score > orig_alpha {
            EXACT
        } else {
            UPPER
        };
        self.tt.store(key, best_move, score_to_tt(best_score, ply), depth, flag);

        if !in_check
            && best_was_quiet
            && best_score.abs() < MATE_BOUND
            && ((flag == EXACT)
                || (flag == LOWER && best_score > static_eval)
                || (flag == UPPER && best_score < static_eval))
        {
            self.update_corr(b, depth, best_score - static_eval);
        }
        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn root(
        &mut self,
        b: &mut FastBoard,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        exclude: &[u16],
        prev_best: u16,
        stop: &AtomicBool,
    ) -> Option<(i32, Vec<FastMove>)> {
        self.root_depth = depth;
        self.pv_len[0] = 0;
        let key = b.hash;
        let tt_move = self.tt.probe(key).map(|e| e.0).unwrap_or(0);
        let mut moves = [FastMove::default(); 256];
        let len = b.gen_moves(&mut moves, false);
        if len == 0 {
            return None;
        }
        let mut scores = [0i32; 256];
        for i in 0..len {
            let m = moves[i];
            let code = m.code16();
            if exclude.contains(&code) {
                scores[i] = i32::MIN;
            } else {
                let mut s = self.order_score(b, m, tt_move, 0, 0, 0, 0);
                if code == prev_best && prev_best != 0 {
                    s = 30_000_000;
                }
                scores[i] = s;
            }
        }

        let mut best: Option<(i32, Vec<FastMove>)> = None;
        let mut searched = 0usize;
        if self.hash_len < 1024 {
            self.hashes[self.hash_len] = key;
            self.hash_len += 1;
        }

        for i in 0..len {
            pick_best(&mut moves[..len], &mut scores[..len], i);
            if scores[i] == i32::MIN {
                break;
            }
            let m = moves[i];
            let Some(undo) = b.make_move(m) else { continue };
            self.prev_moves[0] = m.code16();
            let mut score;
            if searched == 0 {
                score = -self.negamax(b, depth - 1, -beta, -alpha, 1, true, stop);
            } else {
                score = -self.negamax(b, depth - 1, -alpha - 1, -alpha, 1, true, stop);
                if score > alpha && !self.stopped {
                    score = -self.negamax(b, depth - 1, -beta, -alpha, 1, true, stop);
                }
            }
            b.unmake_move(m, undo);
            searched += 1;
            if self.stopped {
                break;
            }
            if score > alpha || best.is_none() {
                alpha = alpha.max(score);
                let mut line = vec![m];
                let clen = self.pv_len[1].min(MAX_PLY - 1);
                for k in 0..clen {
                    line.push(self.pv_table[1][k]);
                }
                best = Some((score, line));
            }
            if alpha >= beta {
                beta = INF;
            }
        }
        self.hash_len -= 1;
        if let Some((s, line)) = &best {
            if !self.stopped && exclude.is_empty() {
                self.tt.store(key, line[0].code16(), *s, depth, EXACT);
            }
        }
        best
    }
}

fn fast_pv_to_shakmaty(pos: &Chess, fms: &[FastMove]) -> Vec<Move> {
    let mut p = pos.clone();
    let mut out = Vec::with_capacity(fms.len());
    let fb = FastBoard::from_shakmaty(&p);
    for &fm in fms {
        let Some(m) = fb.to_shakmaty_move(&p, fm) else { break };
        p.play_unchecked(&m);
        out.push(m);
    }
    out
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
        let root_board = FastBoard::from_shakmaty(pos);

        // Launch Lazy SMP helper threads.
        let smp_stop = Arc::new(AtomicBool::new(false));
        let mut helpers = Vec::new();
        for t_idx in 1..self.threads {
            let tt = self.tt.clone();
            let tn = total_nodes.clone();
            let mut b = root_board.clone();
            let hist = history.to_vec();
            let s_flag = smp_stop.clone();
            let d_ms = if limits.infinite { None } else { limits.movetime_ms };
            let h = std::thread::spawn(move || {
                let mut w = Worker::new(tt, tn, &hist);
                w.start = start;
                w.deadline_ms = d_ms;
                for d in (1 + (t_idx as i32 % 2))..=max_depth as i32 {
                    if s_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = w.root(&mut b, d, -INF, INF, &[], 0, &s_flag);
                    if w.stopped {
                        break;
                    }
                }
            });
            helpers.push(h);
        }

        let mut main = Worker::new(self.tt.clone(), total_nodes.clone(), history);
        main.start = start;
        main.deadline_ms = if limits.infinite { None } else { limits.movetime_ms };
        main.node_limit = limits.nodes;
        let mut b = root_board;

        let mut result: Vec<PvLine> = Vec::new();
        let mut prev_best_codes: Vec<u16> = Vec::new();
        let mut prev_score = 0i32;
        let mut last_best_code = 0u16;
        let mut stability = 0u32;

        for depth in 1..=max_depth {
            let mut iteration: Vec<PvLine> = Vec::new();
            let mut iter_codes: Vec<u16> = Vec::new();
            let mut exclude: Vec<u16> = Vec::new();

            for k in 0..multipv {
                let prev = prev_best_codes.get(k).copied().unwrap_or(0);
                let (mut alpha, mut beta) = if k == 0 && depth >= 5 && prev_score.abs() < MATE_BOUND {
                    (prev_score - 22, prev_score + 22)
                } else {
                    (-INF, INF)
                };
                let mut delta = 22;
                let mut res_line = None;
                loop {
                    let Some((s, line)) = main.root(&mut b, depth as i32, alpha, beta, &exclude, prev, stop) else {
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
                let Some((s, fline)) = res_line else { break };
                let best_c = fline[0].code16();
                if k == 0 {
                    prev_score = s;
                    if best_c == last_best_code {
                        stability = stability.saturating_add(1);
                    } else {
                        last_best_code = best_c;
                        stability = 0;
                    }
                }
                exclude.push(best_c);
                iter_codes.push(best_c);
                let smoves = fast_pv_to_shakmaty(pos, &fline);
                let elapsed = start.elapsed().as_millis() as u64;
                let reported_nodes = total_nodes.load(Ordering::Relaxed).max(main.nodes);
                let info = SearchInfo {
                    depth,
                    multipv: k + 1,
                    score: to_score(s),
                    pv: smoves.clone(),
                    nodes: reported_nodes,
                    nps: if elapsed > 0 { reported_nodes * 1000 / elapsed } else { 0 },
                    time_ms: elapsed,
                };
                on_info(&info);
                iteration.push(PvLine { score: to_score(s), depth, pv: smoves });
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
            prev_best_codes = iter_codes;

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
                score: Score::Cp(0),
                depth: 0,
                pv: vec![m],
            });
        }
        Ok(result)
    }
}
