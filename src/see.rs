//! Static Exchange Evaluation (SEE) and sacrifice detection for move classification.

use crate::eval::{material, role_index, PIECE_VALUE};
use shakmaty::{Bitboard, Board, Chess, Color, Move, Position, Role, Square};

#[derive(Clone, Debug)]
pub struct SacrificeInfo {
    pub role: Role,
    pub value_lost: i32,
}

const ORDER: [Role; 6] = [
    Role::Pawn,
    Role::Knight,
    Role::Bishop,
    Role::Rook,
    Role::Queen,
    Role::King,
];

fn least_valuable_attacker(board: &Board, attackers: Bitboard, color: Color) -> Option<(Square, Role)> {
    let side = board.by_color(color) & attackers;
    if side.is_empty() {
        return None;
    }
    for role in ORDER {
        let bb = side & board.by_role(role);
        if let Some(sq) = bb.first() {
            return Some((sq, role));
        }
    }
    None
}

/// Static Exchange Evaluation on `sq` from the perspective of the piece currently
/// standing on `sq` (negative means the piece owner loses material if the opponent captures).
pub fn see_square(board: &Board, sq: Square) -> i32 {
    let Some(target) = board.piece_at(sq) else {
        return 0;
    };
    let defender = target.color;
    let attacker = defender.other();
    let mut occ = board.occupied();

    let mut gain = [0i32; 32];
    let mut d = 0usize;
    let mut side = attacker;
    let mut current_val = PIECE_VALUE[role_index(target.role)];

    loop {
        let attackers = board.attacks_to(sq, side, occ) & occ;
        let Some((from_sq, role)) = least_valuable_attacker(board, attackers, side) else {
            break;
        };
        occ.toggle(from_sq);

        if d == 0 {
            gain[0] = current_val;
        } else {
            gain[d] = current_val - gain[d - 1];
        }
        current_val = PIECE_VALUE[role_index(role)];
        d += 1;
        side = side.other();
        if d >= 31 {
            break;
        }
    }

    if d == 0 {
        return 0;
    }
    for i in (1..d).rev() {
        gain[i - 1] = -((-gain[i - 1]).max(gain[i]));
    }
    // `gain[0]` is how much the initial attacker gains; negate for the owner.
    -gain[0].max(0)
}

/// Detect whether `played` truly sacrifices material net of what it just captured
/// (e.g. taking a rook with a knight is a net gain, NOT a sacrifice).
pub fn detect_sacrifice(
    pos_before: &Chess,
    pos_after: &Chess,
    played: &Move,
    after_pv: &[Move],
) -> Option<SacrificeInfo> {
    let mover = pos_before.turn();
    let board_after = pos_after.board();
    let captured_val = played
        .capture()
        .map(|r| PIECE_VALUE[role_index(r)])
        .unwrap_or(0);

    // 1. Direct net sacrifice on the destination square of the moved piece.
    let to = played.to();
    if let Some(piece) = board_after.piece_at(to) {
        if piece.color == mover && piece.role != Role::King {
            let see = see_square(board_after, to); // <= 0
            let net = captured_val + see;
            if net <= -150 {
                return Some(SacrificeInfo {
                    role: piece.role,
                    value_lost: -net,
                });
            }
        }
    }

    // 2. Indirect / desperado sacrifice: another major/minor piece of ours is left hanging
    //    and not compensated by what we just captured.
    let ours = board_after.by_color(mover);
    for sq in ours & !board_after.kings() & !board_after.pawns() {
        if sq == to {
            continue;
        }
        let see_before = pos_before
            .board()
            .piece_at(sq)
            .map(|_| see_square(pos_before.board(), sq))
            .unwrap_or(0);
        let see_after = see_square(board_after, sq);
        let net = captured_val + see_after;
        if see_after <= -250 && see_after < see_before - 100 && net <= -150 {
            if let Some(p) = board_after.piece_at(sq) {
                return Some(SacrificeInfo {
                    role: p.role,
                    value_lost: -net,
                });
            }
        }
    }

    // 3. PV net material drop check compared to BEFORE our move.
    let base_diff = material(pos_before.board(), mover) - material(pos_before.board(), mover.other());
    let mut sim = pos_after.clone();
    for (idx, m) in after_pv.iter().take(3).enumerate() {
        sim.play_unchecked(m);
        if idx % 2 == 0 {
            let diff = material(sim.board(), mover) - material(sim.board(), mover.other());
            if base_diff - diff >= 150 {
                return Some(SacrificeInfo {
                    role: played.role(),
                    value_lost: base_diff - diff,
                });
            }
        }
    }

    None
}
