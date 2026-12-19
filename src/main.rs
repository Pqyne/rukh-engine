//! Standalone UCI server for Rukh Engine (Rukh Pro + Rukh Lite).

use rukh_engine::pro::{ProEngine, SharedTt};
use rukh_engine::{hash_position, Analyzer, Limits, SearchInfo};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

fn run_bench(depth: u32, threads: usize, hash_mb: usize) {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8",
    ];
    let mut eng = ProEngine::new(threads, hash_mb);
    let stop = AtomicBool::new(false);
    let limits = Limits {
        depth: Some(depth),
        ..Default::default()
    };
    let mut total_nodes = 0u64;
    let start = Instant::now();
    for (i, fen_str) in fens.iter().enumerate() {
        let pos: Chess = Fen::from_ascii(fen_str.as_bytes())
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let mut last_nodes = 0u64;
        let _ = eng.analyze(&pos, &[], &limits, 1, &stop, &mut |info| {
            last_nodes = info.nodes;
        });
        total_nodes += last_nodes;
        println!("pos {}: {} nodes", i + 1, last_nodes);
    }
    let elapsed = start.elapsed().as_secs_f64().max(0.0001);
    let nps = (total_nodes as f64 / elapsed) as u64;
    println!("===========================");
    println!("Total time (s): {elapsed:.3}");
    println!("Nodes searched: {total_nodes}");
    println!("Nodes/second  : {nps}");
}

fn compute_time_budget(
    time_left: u64,
    inc: u64,
    movestogo: Option<u64>,
) -> (u64, u64) {
    let overhead = 30u64;
    let safe_time = time_left.saturating_sub(overhead).max(10);
    let moves = movestogo.unwrap_or(28).clamp(5, 60);
    let base = safe_time / moves + (inc * 3) / 4;
    let soft = base.clamp(15, (safe_time / 2).max(15));
    let hard = (base * 3).clamp(soft, (safe_time * 8 / 10).max(soft));
    (soft, hard)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("bench") {
        let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
        let threads = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
        run_bench(depth, threads, 64);
        return;
    }

    let stdin = io::stdin();
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let mut hash_mb = 64usize;
    let mut multipv = 1usize;
    let mut shared_tt = Arc::new(SharedTt::new(hash_mb));
    let mut pos = Chess::default();
    let mut history: Vec<u64> = Vec::new();
    let mut stop_flag = Arc::new(AtomicBool::new(false));
    let mut search_handle: Option<std::thread::JoinHandle<()>> = None;

    for line in stdin.lock().lines().map_while(Result::ok) {
        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }
        let mut parts = cmd.split_whitespace();
        match parts.next().unwrap_or("") {
            "uci" => {
                println!("id name Rukh Pro 2.0");
                println!("id author Pqyne");
                println!("option name Threads type spin default {threads} min 1 max 16");
                println!("option name Hash type spin default {hash_mb} min 8 max 1024");
                println!("option name MultiPV type spin default 1 min 1 max 10");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "bench" => {
                let depth = parts.next().and_then(|v| v.parse().ok()).unwrap_or(8);
                run_bench(depth, threads, hash_mb);
            }
            "ucinewgame" => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(h) = search_handle.take() {
                    let _ = h.join();
                }
                shared_tt.clear();
                pos = Chess::default();
                history.clear();
            }
            "setoption" => {
                let tokens: Vec<&str> = parts.collect();
                if let (Some(ni), Some(vi)) = (
                    tokens.iter().position(|&t| t == "name"),
                    tokens.iter().position(|&t| t == "value"),
                ) {
                    let name = tokens[ni + 1..vi].join(" ").to_lowercase();
                    if let Some(val) = tokens.get(vi + 1) {
                        if name == "threads" {
                            if let Ok(t) = val.parse::<usize>() {
                                threads = t.clamp(1, 16);
                            }
                        } else if name == "hash" {
                            if let Ok(h) = val.parse::<usize>() {
                                hash_mb = h.clamp(8, 1024);
                                shared_tt = Arc::new(SharedTt::new(hash_mb));
                            }
                        } else if name == "multipv" {
                            if let Ok(m) = val.parse::<usize>() {
                                multipv = m.clamp(1, 10);
                            }
                        }
                    }
                }
            }
            "position" => {
                let tokens: Vec<&str> = parts.collect();
                let mut idx = 0;
                if tokens.get(idx) == Some(&"startpos") {
                    pos = Chess::default();
                    idx += 1;
                } else if tokens.get(idx) == Some(&"fen") {
                    idx += 1;
                    let mut fen_parts = Vec::new();
                    while idx < tokens.len() && tokens[idx] != "moves" {
                        fen_parts.push(tokens[idx]);
                        idx += 1;
                    }
                    if let Ok(f) = Fen::from_ascii(fen_parts.join(" ").as_bytes()) {
                        if let Ok(p) = f.into_position(CastlingMode::Standard) {
                            pos = p;
                        }
                    }
                }
                history.clear();
                if tokens.get(idx) == Some(&"moves") {
                    for m_str in &tokens[idx + 1..] {
                        if let Ok(u) = UciMove::from_ascii(m_str.as_bytes()) {
                            if let Ok(m) = u.to_move(&pos) {
                                history.push(hash_position(&pos));
                                pos.play_unchecked(&m);
                            }
                        }
                    }
                }
            }
            "go" => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(h) = search_handle.take() {
                    let _ = h.join();
                }
                let mut limits = Limits::default();
                let mut wtime: Option<u64> = None;
                let mut btime: Option<u64> = None;
                let mut winc: u64 = 0;
                let mut binc: u64 = 0;
                let mut movestogo: Option<u64> = None;
                let toks: Vec<&str> = parts.collect();
                let mut i = 0;
                while i < toks.len() {
                    match toks[i] {
                        "depth" => {
                            limits.depth = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "movetime" => {
                            limits.movetime_ms = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "nodes" => {
                            limits.nodes = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "wtime" => {
                            wtime = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "btime" => {
                            btime = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "winc" => {
                            winc = toks.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0);
                            i += 2;
                        }
                        "binc" => {
                            binc = toks.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0);
                            i += 2;
                        }
                        "movestogo" => {
                            movestogo = toks.get(i + 1).and_then(|v| v.parse().ok());
                            i += 2;
                        }
                        "infinite" => {
                            limits.infinite = true;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
                if !limits.infinite && limits.movetime_ms.is_none() {
                    let (t_left, inc) = if pos.turn() == Color::White {
                        (wtime, winc)
                    } else {
                        (btime, binc)
                    };
                    if let Some(t) = t_left {
                        let (soft, hard) = compute_time_budget(t, inc, movestogo);
                        limits.soft_movetime_ms = Some(soft);
                        limits.movetime_ms = Some(hard);
                    }
                }
                stop_flag = Arc::new(AtomicBool::new(false));
                let sf = stop_flag.clone();
                let p_clone = pos.clone();
                let h_clone = history.clone();
                let mut eng = ProEngine::from_shared(shared_tt.clone(), threads);
                search_handle = Some(std::thread::spawn(move || {
                    let mut on_info = |info: &SearchInfo| {
                        let score_str = match info.score {
                            rukh_engine::Score::Cp(c) => format!("cp {c}"),
                            rukh_engine::Score::Mate(n) => format!("mate {n}"),
                        };
                        let pv_str: Vec<String> = info
                            .pv
                            .iter()
                            .map(|m| UciMove::from_move(m, CastlingMode::Standard).to_string())
                            .collect();
                        println!(
                            "info depth {} multipv {} score {} nodes {} nps {} time {} pv {}",
                            info.depth,
                            info.multipv,
                            score_str,
                            info.nodes,
                            info.nps,
                            info.time_ms,
                            pv_str.join(" ")
                        );
                        let _ = io::stdout().flush();
                    };
                    let res = eng.analyze(&p_clone, &h_clone, &limits, multipv, &sf, &mut on_info);
                    let best = res
                        .ok()
                        .and_then(|v| v.into_iter().next())
                        .and_then(|l| l.pv.into_iter().next())
                        .map(|m| UciMove::from_move(&m, CastlingMode::Standard).to_string())
                        .unwrap_or_else(|| "0000".into());
                    println!("bestmove {best}");
                    let _ = io::stdout().flush();
                }));
            }
            "stop" => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(h) = search_handle.take() {
                    let _ = h.join();
                }
            }
            "quit" => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(h) = search_handle.take() {
                    let _ = h.join();
                }
                break;
            }
            _ => {}
        }
        let _ = io::stdout().flush();
    }
}
