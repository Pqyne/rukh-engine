//! Fast internal chess board with:
//! - Compact bitboards + mailbox array (`[u8; 64]`)
//! - O(1) `make_move` / `unmake_move` (no `Chess::clone()` in search)
//! - Incremental Zobrist hash & pawn hash
//! - Zero heap allocation move generation using `shakmaty::attacks` magic tables

use shakmaty::{attacks, Bitboard, Chess, Color, Move, Position, Role, Square};

pub const EMPTY: u8 = 12;

/// Compact move packed into 32 bits (`Copy`).
/// bits 0..6   : from square (0..64)
/// bits 6..12  : to square (0..64)
/// bits 12..15 : promo role (0..5, or 7 = none)
/// bits 15..19 : captured piece (0..11, or 12 = none)
/// bits 19..21 : flags (0=normal, 1=ep, 2=castle, 3=double_pawn)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FastMove(pub u32);

pub const FLAG_NORMAL: u32 = 0;
pub const FLAG_EP: u32 = 1;
pub const FLAG_CASTLE: u32 = 2;
pub const FLAG_DOUBLE: u32 = 3;

impl FastMove {
    #[inline]
    pub const fn new(from: u8, to: u8, promo: u8, cap: u8, flags: u32) -> Self {
        FastMove(
            (from as u32)
                | ((to as u32) << 6)
                | ((promo as u32) << 12)
                | ((cap as u32) << 15)
                | (flags << 19),
        )
    }

    #[inline]
    pub const fn from(self) -> usize {
        (self.0 & 63) as usize
    }

    #[inline]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }

    #[inline]
    pub const fn promo(self) -> u8 {
        ((self.0 >> 12) & 7) as u8
    }

    #[inline]
    pub const fn cap(self) -> u8 {
        ((self.0 >> 15) & 15) as u8
    }

    #[inline]
    pub const fn flags(self) -> u32 {
        (self.0 >> 19) & 3
    }

    #[inline]
    pub const fn is_capture(self) -> bool {
        self.cap() != EMPTY || self.flags() == FLAG_EP
    }

    #[inline]
    pub const fn is_promo(self) -> bool {
        self.promo() < 6
    }

    #[inline]
    pub const fn code16(self) -> u16 {
        (self.0 & 0x7FFF) as u16
    }
}

#[derive(Clone, Copy, Default)]
pub struct Undo {
    pub castling: u8,
    pub ep: u8, // 64 = none
    pub halfmoves: u32,
    pub hash: u64,
    pub pawn_hash: u64,
}

#[inline]
pub const fn role_to_u8(r: Role) -> u8 {
    match r {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

#[inline]
pub const fn u8_to_role(r: u8) -> Role {
    match r {
        0 => Role::Pawn,
        1 => Role::Knight,
        2 => Role::Bishop,
        3 => Role::Rook,
        4 => Role::Queen,
        _ => Role::King,
    }
}

#[inline]
pub const fn make_piece(color: usize, role: u8) -> u8 {
    (color as u8) * 6 + role
}

#[inline]
pub const fn piece_color(p: u8) -> usize {
    (p / 6) as usize
}

#[inline]
pub const fn piece_role(p: u8) -> u8 {
    p % 6
}

// Deterministic Zobrist keys (generated at runtime once? No, const splitmix64!).
const fn sm64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const fn gen_piece_keys() -> [[u64; 64]; 12] {
    let mut keys = [[0u64; 64]; 12];
    let mut p = 0;
    while p < 12 {
        let mut s = 0;
        while s < 64 {
            keys[p][s] = sm64((p as u64) * 1000 + (s as u64) + 1);
            s += 1;
        }
        p += 1;
    }
    keys
}

const fn gen_castle_keys() -> [u64; 16] {
    let mut keys = [0u64; 16];
    let mut i = 0;
    while i < 16 {
        keys[i] = sm64(20_000 + i as u64);
        i += 1;
    }
    keys
}

const fn gen_ep_keys() -> [u64; 65] {
    let mut keys = [0u64; 65];
    let mut i = 0;
    while i < 65 {
        keys[i] = sm64(30_000 + i as u64);
        i += 1;
    }
    keys
}

const PIECE_KEYS: [[u64; 64]; 12] = gen_piece_keys();
const CASTLE_KEYS: [u64; 16] = gen_castle_keys();
const EP_KEYS: [u64; 65] = gen_ep_keys();
const TURN_KEY: u64 = sm64(40_001);

#[derive(Clone)]
pub struct FastBoard {
    pub mailbox: [u8; 64],
    pub by_color: [u64; 2],
    pub by_role: [u64; 6],
    pub turn: usize, // 0 = White, 1 = Black
    pub castling: u8, // bit0=WK, bit1=WQ, bit2=BK, bit3=BQ
    pub ep: u8, // 0..63 or 64 = none
    pub halfmoves: u32,
    pub hash: u64,
    pub pawn_hash: u64,
}

impl FastBoard {
    pub fn from_shakmaty(pos: &Chess) -> Self {
        let mut b = FastBoard {
            mailbox: [EMPTY; 64],
            by_color: [0; 2],
            by_role: [0; 6],
            turn: if pos.turn() == Color::White { 0 } else { 1 },
            castling: 0,
            ep: 64,
            halfmoves: pos.halfmoves(),
            hash: 0,
            pawn_hash: 0,
        };
        let board = pos.board();
        for (sq, piece) in board.iter() {
            let s = usize::from(sq);
            let c = if piece.color == Color::White { 0 } else { 1 };
            let r = role_to_u8(piece.role);
            let p = make_piece(c, r);
            b.mailbox[s] = p;
            let bit = 1u64 << s;
            b.by_color[c] |= bit;
            b.by_role[r as usize] |= bit;
            b.hash ^= PIECE_KEYS[p as usize][s];
            if r == 0 {
                b.pawn_hash ^= PIECE_KEYS[p as usize][s];
            }
        }
        let castles = pos.castles();
        if castles.has(Color::White, shakmaty::CastlingSide::KingSide) {
            b.castling |= 1;
        }
        if castles.has(Color::White, shakmaty::CastlingSide::QueenSide) {
            b.castling |= 2;
        }
        if castles.has(Color::Black, shakmaty::CastlingSide::KingSide) {
            b.castling |= 4;
        }
        if castles.has(Color::Black, shakmaty::CastlingSide::QueenSide) {
            b.castling |= 8;
        }
        if let Some(ep) = pos.ep_square(shakmaty::EnPassantMode::Legal) {
            b.ep = usize::from(ep) as u8;
        }
        b.hash ^= CASTLE_KEYS[b.castling as usize];
        b.hash ^= EP_KEYS[b.ep as usize];
        if b.turn == 1 {
            b.hash ^= TURN_KEY;
        }
        b
    }

    #[inline]
    pub fn occupied(&self) -> u64 {
        self.by_color[0] | self.by_color[1]
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> Option<usize> {
        let bb = self.by_color[color] & self.by_role[5];
        if bb == 0 {
            None
        } else {
            Some(bb.trailing_zeros() as usize)
        }
    }

    #[inline]
    pub fn is_attacked(&self, sq: usize, by_color: usize) -> bool {
        let s = Square::new(sq as u32);
        let occ = Bitboard(self.occupied());
        let attackers = self.by_color[by_color];
        let pawns = attackers & self.by_role[0];
        let defender = if by_color == 0 { Color::Black } else { Color::White };
        if (attacks::pawn_attacks(defender, s).0 & pawns) != 0 {
            return true;
        }
        if (attacks::knight_attacks(s).0 & (attackers & self.by_role[1])) != 0 {
            return true;
        }
        if (attacks::king_attacks(s).0 & (attackers & self.by_role[5])) != 0 {
            return true;
        }
        let bishops = attackers & (self.by_role[2] | self.by_role[4]);
        if bishops != 0 && (attacks::bishop_attacks(s, occ).0 & bishops) != 0 {
            return true;
        }
        let rooks = attackers & (self.by_role[3] | self.by_role[4]);
        if rooks != 0 && (attacks::rook_attacks(s, occ).0 & rooks) != 0 {
            return true;
        }
        false
    }

    #[inline]
    pub fn in_check(&self, color: usize) -> bool {
        if let Some(ksq) = self.king_sq(color) {
            self.is_attacked(ksq, color ^ 1)
        } else {
            false
        }
    }

    #[inline]
    fn set_piece(&mut self, sq: usize, p: u8) {
        let bit = 1u64 << sq;
        let c = piece_color(p);
        let r = piece_role(p);
        self.mailbox[sq] = p;
        self.by_color[c] |= bit;
        self.by_role[r as usize] |= bit;
        self.hash ^= PIECE_KEYS[p as usize][sq];
        if r == 0 {
            self.pawn_hash ^= PIECE_KEYS[p as usize][sq];
        }
    }

    #[inline]
    fn remove_piece(&mut self, sq: usize) -> u8 {
        let p = self.mailbox[sq];
        let bit = 1u64 << sq;
        let c = piece_color(p);
        let r = piece_role(p);
        self.mailbox[sq] = EMPTY;
        self.by_color[c] ^= bit;
        self.by_role[r as usize] ^= bit;
        self.hash ^= PIECE_KEYS[p as usize][sq];
        if r == 0 {
            self.pawn_hash ^= PIECE_KEYS[p as usize][sq];
        }
        p
    }

    /// Make a pseudo-legal move. Returns `false` if it leaves own king in check (and unmakes automatically!).
    pub fn make_move(&mut self, m: FastMove) -> Option<Undo> {
        let undo = Undo {
            castling: self.castling,
            ep: self.ep,
            halfmoves: self.halfmoves,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
        };
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let us = self.turn;
        let them = us ^ 1;

        self.hash ^= CASTLE_KEYS[self.castling as usize];
        self.hash ^= EP_KEYS[self.ep as usize];
        self.ep = 64;

        let moved = self.remove_piece(from);
        let moved_role = piece_role(moved);

        if flags == FLAG_EP {
            let cap_sq = if us == 0 { to - 8 } else { to + 8 };
            self.remove_piece(cap_sq);
            self.halfmoves = 0;
        } else if m.cap() != EMPTY {
            self.remove_piece(to);
            self.halfmoves = 0;
        } else if moved_role == 0 {
            self.halfmoves = 0;
        } else {
            self.halfmoves += 1;
        }

        let placed = if m.promo() < 6 {
            make_piece(us, m.promo())
        } else {
            moved
        };
        self.set_piece(to, placed);

        if flags == FLAG_CASTLE {
            if to == 6 {
                let r = self.remove_piece(7);
                self.set_piece(5, r);
            } else if to == 2 {
                let r = self.remove_piece(0);
                self.set_piece(3, r);
            } else if to == 62 {
                let r = self.remove_piece(63);
                self.set_piece(61, r);
            } else if to == 58 {
                let r = self.remove_piece(56);
                self.set_piece(59, r);
            }
        } else if flags == FLAG_DOUBLE {
            self.ep = (if us == 0 { from + 8 } else { from - 8 }) as u8;
        }

        // Update castling rights.
        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= CASTLE_KEYS[self.castling as usize];
        self.hash ^= EP_KEYS[self.ep as usize];
        self.turn = them;
        self.hash ^= TURN_KEY;

        if self.in_check(us) {
            self.unmake_move(m, undo);
            return None;
        }
        Some(undo)
    }

    pub fn unmake_move(&mut self, m: FastMove, undo: Undo) {
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let them = self.turn;
        let us = them ^ 1;
        self.turn = us;

        let cur = self.mailbox[to];
        let orig = if m.promo() < 6 {
            make_piece(us, 0)
        } else {
            cur
        };

        // Restore bitboards & mailbox directly.
        let to_bit = 1u64 << to;
        let from_bit = 1u64 << from;
        self.mailbox[to] = EMPTY;
        self.by_color[us] ^= to_bit;
        self.by_role[piece_role(cur) as usize] ^= to_bit;

        self.mailbox[from] = orig;
        self.by_color[us] |= from_bit;
        self.by_role[piece_role(orig) as usize] |= from_bit;

        if flags == FLAG_EP {
            let cap_sq = if us == 0 { to - 8 } else { to + 8 };
            let cap_p = make_piece(them, 0);
            let cb = 1u64 << cap_sq;
            self.mailbox[cap_sq] = cap_p;
            self.by_color[them] |= cb;
            self.by_role[0] |= cb;
        } else if m.cap() != EMPTY {
            let cap_p = m.cap();
            self.mailbox[to] = cap_p;
            self.by_color[them] |= to_bit;
            self.by_role[piece_role(cap_p) as usize] |= to_bit;
        }

        if flags == FLAG_CASTLE {
            if to == 6 {
                let rp = make_piece(0, 3);
                self.mailbox[5] = EMPTY;
                self.mailbox[7] = rp;
                self.by_color[0] ^= (1u64 << 5) | (1u64 << 7);
                self.by_role[3] ^= (1u64 << 5) | (1u64 << 7);
            } else if to == 2 {
                let rp = make_piece(0, 3);
                self.mailbox[3] = EMPTY;
                self.mailbox[0] = rp;
                self.by_color[0] ^= (1u64 << 3) | (1u64 << 0);
                self.by_role[3] ^= (1u64 << 3) | (1u64 << 0);
            } else if to == 62 {
                let rp = make_piece(1, 3);
                self.mailbox[61] = EMPTY;
                self.mailbox[63] = rp;
                self.by_color[1] ^= (1u64 << 61) | (1u64 << 63);
                self.by_role[3] ^= (1u64 << 61) | (1u64 << 63);
            } else if to == 58 {
                let rp = make_piece(1, 3);
                self.mailbox[59] = EMPTY;
                self.mailbox[56] = rp;
                self.by_color[1] ^= (1u64 << 59) | (1u64 << 56);
                self.by_role[3] ^= (1u64 << 59) | (1u64 << 56);
            }
        }

        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmoves = undo.halfmoves;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
    }

    pub fn make_null_move(&mut self) -> Undo {
        let undo = Undo {
            castling: self.castling,
            ep: self.ep,
            halfmoves: self.halfmoves,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
        };
        self.hash ^= EP_KEYS[self.ep as usize];
        self.ep = 64;
        self.hash ^= EP_KEYS[64];
        self.turn ^= 1;
        self.hash ^= TURN_KEY;
        self.halfmoves += 1;
        undo
    }

    pub fn unmake_null_move(&mut self, undo: Undo) {
        self.turn ^= 1;
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmoves = undo.halfmoves;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
    }

    /// Generate pseudo-legal moves into a stack array; returns number of moves generated.
    pub fn gen_moves(&self, out: &mut [FastMove; 256], captures_only: bool) -> usize {
        let mut count = 0usize;
        let us = self.turn;
        let them = us ^ 1;
        let occ = Bitboard(self.occupied());
        let ours = self.by_color[us];
        let theirs = self.by_color[them];
        let target_mask = if captures_only { theirs } else { !ours };

        // Pawns.
        let mut pawns = ours & self.by_role[0];
        let promo_rank = if us == 0 { 6 } else { 1 };
        let start_rank = if us == 0 { 1 } else { 6 };
        let dir: i32 = if us == 0 { 8 } else { -8 };
        let color_s = if us == 0 { Color::White } else { Color::Black };

        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let rank = from / 8;

            // Captures.
            let mut att = attacks::pawn_attacks(color_s, Square::new(from as u32)).0 & theirs;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                let cap = self.mailbox[to];
                if rank == promo_rank {
                    for pr in [4u8, 3, 2, 1] {
                        out[count] = FastMove::new(from as u8, to as u8, pr, cap, FLAG_NORMAL);
                        count += 1;
                    }
                } else {
                    out[count] = FastMove::new(from as u8, to as u8, 7, cap, FLAG_NORMAL);
                    count += 1;
                }
            }
            // En passant.
            if self.ep < 64 {
                let ep_bit = 1u64 << self.ep;
                if (attacks::pawn_attacks(color_s, Square::new(from as u32)).0 & ep_bit) != 0 {
                    out[count] = FastMove::new(from as u8, self.ep, 7, make_piece(them, 0), FLAG_EP);
                    count += 1;
                }
            }
            // Pushes.
            let push_to = (from as i32 + dir) as usize;
            if self.mailbox[push_to] == EMPTY {
                if rank == promo_rank {
                    for pr in [4u8, 3, 2, 1] {
                        out[count] = FastMove::new(from as u8, push_to as u8, pr, EMPTY, FLAG_NORMAL);
                        count += 1;
                    }
                } else if !captures_only {
                    out[count] = FastMove::new(from as u8, push_to as u8, 7, EMPTY, FLAG_NORMAL);
                    count += 1;
                    if rank == start_rank {
                        let d_to = (push_to as i32 + dir) as usize;
                        if self.mailbox[d_to] == EMPTY {
                            out[count] = FastMove::new(from as u8, d_to as u8, 7, EMPTY, FLAG_DOUBLE);
                            count += 1;
                        }
                    }
                }
            }
        }

        // Knights.
        let mut knights = ours & self.by_role[1];
        while knights != 0 {
            let from = knights.trailing_zeros() as usize;
            knights &= knights - 1;
            let mut att = attacks::knight_attacks(Square::new(from as u32)).0 & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                out[count] = FastMove::new(from as u8, to as u8, 7, self.mailbox[to], FLAG_NORMAL);
                count += 1;
            }
        }

        // Bishops & Queens.
        let mut bq = ours & (self.by_role[2] | self.by_role[4]);
        while bq != 0 {
            let from = bq.trailing_zeros() as usize;
            bq &= bq - 1;
            let mut att = attacks::bishop_attacks(Square::new(from as u32), occ).0 & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                out[count] = FastMove::new(from as u8, to as u8, 7, self.mailbox[to], FLAG_NORMAL);
                count += 1;
            }
        }

        // Rooks & Queens.
        let mut rq = ours & (self.by_role[3] | self.by_role[4]);
        while rq != 0 {
            let from = rq.trailing_zeros() as usize;
            rq &= rq - 1;
            let mut att = attacks::rook_attacks(Square::new(from as u32), occ).0 & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                out[count] = FastMove::new(from as u8, to as u8, 7, self.mailbox[to], FLAG_NORMAL);
                count += 1;
            }
        }

        // King.
        if let Some(from) = self.king_sq(us) {
            let mut att = attacks::king_attacks(Square::new(from as u32)).0 & target_mask;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                out[count] = FastMove::new(from as u8, to as u8, 7, self.mailbox[to], FLAG_NORMAL);
                count += 1;
            }
            if !captures_only && !self.is_attacked(from, them) {
                if us == 0 {
                    if (self.castling & 1) != 0
                        && self.mailbox[5] == EMPTY
                        && self.mailbox[6] == EMPTY
                        && !self.is_attacked(5, 1)
                        && !self.is_attacked(6, 1)
                    {
                        out[count] = FastMove::new(4, 6, 7, EMPTY, FLAG_CASTLE);
                        count += 1;
                    }
                    if (self.castling & 2) != 0
                        && self.mailbox[3] == EMPTY
                        && self.mailbox[2] == EMPTY
                        && self.mailbox[1] == EMPTY
                        && !self.is_attacked(3, 1)
                        && !self.is_attacked(2, 1)
                    {
                        out[count] = FastMove::new(4, 2, 7, EMPTY, FLAG_CASTLE);
                        count += 1;
                    }
                } else {
                    if (self.castling & 4) != 0
                        && self.mailbox[61] == EMPTY
                        && self.mailbox[62] == EMPTY
                        && !self.is_attacked(61, 0)
                        && !self.is_attacked(62, 0)
                    {
                        out[count] = FastMove::new(60, 62, 7, EMPTY, FLAG_CASTLE);
                        count += 1;
                    }
                    if (self.castling & 8) != 0
                        && self.mailbox[59] == EMPTY
                        && self.mailbox[58] == EMPTY
                        && self.mailbox[57] == EMPTY
                        && !self.is_attacked(59, 0)
                        && !self.is_attacked(58, 0)
                    {
                        out[count] = FastMove::new(60, 58, 7, EMPTY, FLAG_CASTLE);
                        count += 1;
                    }
                }
            }
        }

        count
    }

    pub fn to_shakmaty_move(&self, pos: &Chess, m: FastMove) -> Option<Move> {
        let from = Square::new(m.from() as u32);
        let to = Square::new(m.to() as u32);
        let promo = (m.promo() < 6).then(|| u8_to_role(m.promo()));
        let uci = shakmaty::uci::UciMove::Normal { from, to, promotion: promo };
        uci.to_move(pos).ok()
    }

    pub fn perft(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = [FastMove::default(); 256];
        let len = self.gen_moves(&mut moves, false);
        let mut nodes = 0u64;
        for i in 0..len {
            let m = moves[i];
            if let Some(u) = self.make_move(m) {
                nodes += self.perft(depth - 1);
                self.unmake_move(m, u);
            }
        }
        nodes
    }

    pub fn is_insufficient_material(&self) -> bool {
        if (self.by_role[0] | self.by_role[3] | self.by_role[4]) != 0 {
            return false;
        }
        let minors = (self.by_role[1] | self.by_role[2]).count_ones();
        minors <= 1
    }
}

const CASTLE_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = 15 & !2;
    m[4] = 15 & !3;
    m[7] = 15 & !1;
    m[56] = 15 & !8;
    m[60] = 15 & !12;
    m[63] = 15 & !4;
    m
};

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;
    use shakmaty::CastlingMode;

    #[test]
    fn perft_startpos() {
        let mut b = FastBoard::from_shakmaty(&Chess::default());
        assert_eq!(b.perft(1), 20);
        assert_eq!(b.perft(2), 400);
        assert_eq!(b.perft(3), 8902);
        assert_eq!(b.perft(4), 197_281);
    }

    #[test]
    fn perft_kiwipete() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        let pos: Chess = Fen::from_ascii(fen.as_bytes())
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut b = FastBoard::from_shakmaty(&pos);
        assert_eq!(b.perft(1), 48);
        assert_eq!(b.perft(2), 2039);
        assert_eq!(b.perft(3), 97862);
    }
}
