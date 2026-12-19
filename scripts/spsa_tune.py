import argparse
import math
import random
import sys
import chess
import chess.engine

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
]


def play_pair(
    eng_a: chess.engine.SimpleEngine,
    eng_b: chess.engine.SimpleEngine,
    opening: list[str],
    movetime: float,
) -> float:
    """Returns score for eng_a across 2 games (White and Black)."""
    score = 0.0
    limit = chess.engine.Limit(time=movetime)
    for a_white in (True, False):
        board = chess.Board()
        for uci in opening:
            board.push_uci(uci)
        while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 140:
            active = eng_a if (board.turn == chess.WHITE) == a_white else eng_b
            res = active.play(board, limit)
            if res.move is None:
                break
            board.push(res.move)
        result = board.result(claim_draw=True)
        if result == "1-0":
            score += 1.0 if a_white else 0.0
        elif result == "0-1":
            score += 0.0 if a_white else 1.0
        else:
            score += 0.5
    return score


def elo_diff(score: float) -> float:
    score = max(0.001, min(0.999, score))
    return -400.0 * math.log10(1.0 / score - 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rukh Engine quick SPSA/Elo validation harness")
    parser.add_argument("--eng", required=True, help="Path to rukh-engine.exe")
    parser.add_argument("--ref", required=True, help="Path to reference engine (e.g. stockfish.exe)")
    parser.add_argument("--ref-elo", type=int, default=2750)
    parser.add_argument("--pairs", type=int, default=4, help="Number of opening pairs (2 games each)")
    parser.add_argument("--movetime", type=float, default=0.12)
    args = parser.parse_args()

    eng = chess.engine.SimpleEngine.popen_uci(args.eng)
    ref = chess.engine.SimpleEngine.popen_uci(args.ref)
    eng.configure({"Threads": 1})
    ref.configure({"Threads": 1, "UCI_LimitStrength": True, "UCI_Elo": args.ref_elo})

    total_score = 0.0
    total_games = args.pairs * 2
    try:
        for p in range(args.pairs):
            opening = random.choice(OPENINGS)
            s = play_pair(eng, ref, opening, args.movetime)
            total_score += s
            print(f"Pair {p + 1}/{args.pairs} ({' '.join(opening)}): {s:.1f}/2.0", flush=True)
    finally:
        eng.quit()
        ref.quit()

    pct = total_score / total_games if total_games else 0.5
    diff = elo_diff(pct)
    print("========================================")
    print(f"Score  : {total_score:.1f}/{total_games} ({pct * 100:.1f}%)")
    print(f"EloDiff: {diff:+.0f}")
    print(f"Est.Elo: {args.ref_elo + diff:.0f} (vs {args.ref_elo})")
    print("========================================")


if __name__ == "__main__":
    main()
