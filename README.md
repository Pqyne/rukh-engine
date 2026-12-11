# Rukh Engine

Standalone UCI chess engine written in Rust (`Rukh Pro` + `Rukh Lite`), built on `shakmaty`.

## Features
- **Rukh Pro**: Lazy SMP multi-threading, lock-free shared transposition table, Aspiration Windows, SEE pruning, Futility/Razoring, Null-Move Pruning, LMR, Countermove + Gravity History, Mobility, King Safety, and Pawn Structure evaluation.
- **Rukh Lite**: Fast single-threaded engine with PeSTO evaluation.
- Full **UCI** protocol support (`uci`, `isready`, `setoption name Threads/Hash`, `position startpos/fen moves ...`, `go depth/movetime/nodes/infinite`, `stop`, `quit`).

## Build & Run
```bash
cargo build --release
./target/release/rukh-engine
```

## License
This project is licensed under the [MIT License](LICENSE).
