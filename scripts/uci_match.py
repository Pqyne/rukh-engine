import argparse
import math
import sys
import chess
import chess.engine

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


OPENINGS = [
    [],  # Starting position
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
]


def elo_diff(score: float) -> float:
    score = max(0.001, min(0.999, score))
    return -400.0 * math.log10(1.0 / score - 1.0)


def parse_opts(opt_list: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in opt_list:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if v.lower() == "true":
            out[k] = True
        elif v.lower() == "false":
            out[k] = False
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick UCI match runner")
    parser.add_argument("--eng1", required=True, help="Path to engine 1")
    parser.add_argument("--eng2", required=True, help="Path to engine 2")
    parser.add_argument("--name1", default="Rukh Pro 2.0")
    parser.add_argument("--name2", default="Stockfish")
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--movetime", type=float, default=0.1, help="Seconds per move")
    parser.add_argument("--opt1", action="append", default=[])
    parser.add_argument("--opt2", action="append", default=[])
    parser.add_argument("--base-elo", type=int, default=0, help="Known Elo of engine 2")
    args = parser.parse_args()

    e1 = chess.engine.SimpleEngine.popen_uci(args.eng1)
    e2 = chess.engine.SimpleEngine.popen_uci(args.eng2)

    opts1 = parse_opts(args.opt1)
    opts2 = parse_opts(args.opt2)
    if opts1:
        e1.configure(opts1)
    if opts2:
        e2.configure(opts2)

    limit = chess.engine.Limit(time=args.movetime)
    w, d, l = 0, 0, 0

    try:
        for i in range(args.games):
            board = chess.Board()
            opening = OPENINGS[(i // 2) % len(OPENINGS)]
            for uci in opening:
                board.push_uci(uci)

            eng1_is_white = (i % 2 == 0)
            white_eng = e1 if eng1_is_white else e2
            black_eng = e2 if eng1_is_white else e1

            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
                active = white_eng if board.turn == chess.WHITE else black_eng
                res = active.play(board, limit)
                if res.move is None:
                    break
                board.push(res.move)

            result = board.result(claim_draw=True)
            if result == "1-0":
                if eng1_is_white:
                    w += 1
                    tag = f"{args.name1} WIN"
                else:
                    l += 1
                    tag = f"{args.name2} WIN"
            elif result == "0-1":
                if eng1_is_white:
                    l += 1
                    tag = f"{args.name2} WIN"
                else:
                    w += 1
                    tag = f"{args.name1} WIN"
            else:
                d += 1
                tag = "DRAW"

            print(
                f"Game {i + 1}/{args.games} "
                f"({args.name1} as {'W' if eng1_is_white else 'B'}): "
                f"{result} -> {tag} ({board.fullmove_number} moves)",
                flush=True,
            )
    finally:
        e1.quit()
        e2.quit()

    total = w + d + l
    score = (w + 0.5 * d) / total if total else 0.5
    diff = elo_diff(score)
    print("========================================")
    print(f"{args.name1} vs {args.name2}")
    print(f"Result : +{w} ={d} -{l}  (Score: {score * 100:.1f}%)")
    print(f"EloDiff: {diff:+.0f}")
    if args.base_elo > 0:
        print(f"Est.Elo: {args.base_elo + diff:.0f} (vs {args.base_elo})")
    print("========================================")


if __name__ == "__main__":
    main()
