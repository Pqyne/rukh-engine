# Rukh Engine

Standalone UCI chess engine written in Rust (`Rukh Pro` + `Rukh Lite`), built on `shakmaty`.

## Features
- **Rukh Pro**: Lazy SMP multi-threading, lock-free shared transposition table, Aspiration Windows, SEE pruning, Futility/Razoring, Null-Move Pruning, LMR, Countermove + Gravity History, Mobility, King Safety, and Pawn Structure evaluation.
- **Rukh Lite**: Fast single-threaded engine with PeSTO evaluation.
- Full **UCI** protocol support (`uci`, `isready`, `setoption name Threads/Hash`, `position startpos/fen moves ...`, `go depth/movetime/nodes/infinite`, `stop`, `quit`).

## Download & Run
Download `rukh-engine.exe` from the [Releases](https://github.com/Pqyne/rukh-engine/releases/latest) page and run it in any UCI-compatible chess GUI or terminal:
```bash
rukh-engine.exe
```

## License
This project is licensed under the [MIT License](LICENSE).
