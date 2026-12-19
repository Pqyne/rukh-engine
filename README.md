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
