# Rukh Engine

Standalone UCI chess engine written in Rust (`Rukh Pro` + `Rukh Lite`), built on `shakmaty`.

## Features
- **Rukh Pro**: Lazy SMP multi-threading, lock-free shared transposition table, Aspiration Windows, SEE pruning, Futility/Razoring, Null-Move Pruning, LMR, Countermove + Gravity History, Mobility, King Safety, and Pawn Structure evaluation.
- **Rukh Lite**: Fast single-threaded engine with PeSTO evaluation.
- **UCI** protocol support (`uci`, `isready`, `setoption name Threads/Hash/MultiPV`, `position startpos/fen moves ...`, `go depth/movetime/nodes/infinite`, `stop`, `quit`).

## Download & Run
Download `rukh-engine.exe` from the [Releases](https://github.com/Pqyne/rukh-engine/releases/latest) page and run it in any UCI-compatible chess GUI or terminal:
```bash
rukh-engine.exe
```

## Build from source
```bash
cargo build --release
```
The compiled binary is written to `target/release/rukh-engine` (`rukh-engine.exe` on Windows).

## Tests
```bash
cargo test
```

## NNUE evaluation (`rukh-nnue`)
`rukh-engine` integrates [`rukh-nnue`](https://github.com/Pqyne/rukh-nnue) via `src/nnue_eval.rs`:
- `NnueEvaluator::load("rukh.nnue")` loads trained NNUE weights.
- `eval_with_fallback(&pos, maybe_net)` evaluates with NNUE when loaded and falls back to classic PeSTO evaluation otherwise.

## Measuring Elo
No calibrated Elo rating is published yet because `cutechess-cli` / `fastchess` and a reference engine are not run in CI. To measure Elo locally:
```bash
cutechess-cli \
  -engine name=Rukh cmd=./target/release/rukh-engine \
  -engine name=Stockfish cmd=stockfish option.UCI_LimitStrength=true option.UCI_Elo=2000 \
  -each proto=uci tc=10+0.1 \
  -games 100 -repeat -concurrency 4
```

## Benchmark sample
Measured on Windows 11 (`release` build, `position startpos`, `go depth 6`):
```text
info depth 1 multipv 1 score cp 36 nodes 24 nps 24000 time 1 pv e2e4
info depth 2 multipv 1 score cp 12 nodes 64 nps 64000 time 1 pv e2e4 e7e5
info depth 3 multipv 1 score cp 33 nodes 135 nps 135000 time 1 pv e2e4 e7e5 d2d4
info depth 4 multipv 1 score cp 12 nodes 383 nps 191500 time 2 pv e2e4 e7e5 d2d4 b8c6
bestmove e2e4
```

## License
MIT
