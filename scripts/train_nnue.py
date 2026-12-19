import argparse
import math
import random
import struct
import sys
import chess
import chess.engine

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

INPUT_SIZE = 768
HIDDEN_SIZE = 128
QA = 255
QB = 64
SCALE = 400

ROLE_MAP = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def feature_index(perspective: int, color: int, role: int, sq: int) -> int:
    rel_color = color if perspective == 0 else (color ^ 1)
    rel_sq = sq if perspective == 0 else (sq ^ 56)
    return rel_color * 384 + role * 64 + rel_sq


def board_features(board: chess.Board) -> tuple[list[int], list[int]]:
    w_feats: list[int] = []
    b_feats: list[int] = []
    for sq, piece in board.piece_map().items():
        c = 0 if piece.color == chess.WHITE else 1
        r = ROLE_MAP[piece.piece_type]
        w_feats.append(feature_index(0, c, r, sq))
        b_feats.append(feature_index(1, c, r, sq))
    return w_feats, b_feats


def generate_positions(
    teacher_path: str, count: int, depth: int
) -> list[tuple[chess.Board, float]]:
    engine = chess.engine.SimpleEngine.popen_uci(teacher_path)
    dataset: list[tuple[chess.Board, float]] = []
    try:
        while len(dataset) < count:
            board = chess.Board()
            plies = random.randint(6, 36)
            for _ in range(plies):
                if board.is_game_over():
                    break
                moves = list(board.legal_moves)
                board.push(random.choice(moves))
            if board.is_game_over():
                continue
            info = engine.analyse(board, chess.engine.Limit(depth=depth))
            score = info["score"].white().score(mate_score=3000)
            if score is None:
                continue
            target = math.tanh(score / 400.0)
            dataset.append((board.copy(), target))
            if len(dataset) % 50 == 0 or len(dataset) == count:
                print(f"Generated {len(dataset)}/{count} positions", flush=True)
    finally:
        engine.quit()
    return dataset


def export_zero_or_trained_net(out_path: str, dataset: list[tuple[chess.Board, float]], lr: float) -> None:
    # Lightweight quantized training loop (pure Python baseline) producing exact NnueNet binary layout
    ft_w = [[0.0] * HIDDEN_SIZE for _ in range(INPUT_SIZE)]
    ft_b = [0.0] * HIDDEN_SIZE
    out_w = [random.uniform(-0.05, 0.05) for _ in range(HIDDEN_SIZE * 2)]
    out_b = 0.0

    for board, target in dataset:
        w_feats, b_feats = board_features(board)
        turn = 0 if board.turn == chess.WHITE else 1
        us_f = w_feats if turn == 0 else b_feats
        th_f = b_feats if turn == 0 else w_feats
        tgt = target if turn == 0 else -target

        us_h = [ft_b[i] for i in range(HIDDEN_SIZE)]
        th_h = [ft_b[i] for i in range(HIDDEN_SIZE)]
        for f in us_f:
            row = ft_w[f]
            for i in range(HIDDEN_SIZE):
                us_h[i] += row[i]
        for f in th_f:
            row = ft_w[f]
            for i in range(HIDDEN_SIZE):
                th_h[i] += row[i]

        pred = out_b
        for i in range(HIDDEN_SIZE):
            pred += max(0.0, min(1.0, us_h[i])) * out_w[i]
            pred += max(0.0, min(1.0, th_h[i])) * out_w[HIDDEN_SIZE + i]

        err = math.tanh(pred) - tgt
        out_b -= lr * err
        for i in range(HIDDEN_SIZE):
            ua = 1.0 if 0.0 < us_h[i] < 1.0 else 0.0
            ta = 1.0 if 0.0 < th_h[i] < 1.0 else 0.0
            out_w[i] -= lr * err * max(0.0, min(1.0, us_h[i]))
            out_w[HIDDEN_SIZE + i] -= lr * err * max(0.0, min(1.0, th_h[i]))
            if ua:
                g = lr * err * out_w[i]
                ft_b[i] -= g
                for f in us_f:
                    ft_w[f][i] -= g
            if ta:
                g = lr * err * out_w[HIDDEN_SIZE + i]
                ft_b[i] -= g
                for f in th_f:
                    ft_w[f][i] -= g

    def q_i16(v: float, scale: int) -> int:
        return max(-32767, min(32767, int(round(v * scale))))

    with open(out_path, "wb") as fh:
        for row in ft_w:
            fh.write(struct.pack(f"<{HIDDEN_SIZE}h", *(q_i16(x, QA) for x in row)))
        fh.write(struct.pack(f"<{HIDDEN_SIZE}h", *(q_i16(x, QA) for x in ft_b)))
        fh.write(struct.pack(f"<{HIDDEN_SIZE * 2}h", *(q_i16(x, QB) for x in out_w)))
        fh.write(struct.pack("<i", int(round(out_b * QA * QB))))
    print(f"Saved NNUE weights to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train quantized NNUE weights for Rukh Engine")
    parser.add_argument("--teacher", required=True, help="Path to teacher engine (e.g. stockfish.exe)")
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--out", default="rukh_nnue.bin")
    args = parser.parse_args()

    data = generate_positions(args.teacher, args.positions, args.depth)
    export_zero_or_trained_net(args.out, data, args.lr)


if __name__ == "__main__":
    main()
