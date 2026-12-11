//! Standalone UCI server for Rukh Engine (Rukh Pro + Rukh Lite).

use rukh_engine::pro::ProEngine;
use rukh_engine::{hash_position, Analyzer, Limits, SearchInfo};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Position};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn main() {
    let stdin = io::stdin();
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
    let mut hash_mb = 64usize;
    let mut multipv = 1usize;
    let mut engine = ProEngine::new(threads, hash_mb);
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
                println!("id name Rukh Pro 1.0");
                println!("id author Pqyne");
                println!("option name Threads type spin default {threads} min 1 max 16");
                println!("option name Hash type spin default {hash_mb} min 8 max 1024");
                println!("option name MultiPV type spin default 1 min 1 max 10");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                pos = Chess::default();
                history.clear();
            }
            "setoption" => {
                let tokens: Vec<&str> = parts.collect();
                if let (Some(ni), Some(vi)) = (tokens.iter().position(|&t| t == "name"), tokens.iter().position(|&t| t == "value")) {
                    let name = tokens[ni + 1..vi].join(" ").to_lowercase();
                    if let Some(val) = tokens.get(vi + 1) {
                        if name == "threads" {
                            if let Ok(t) = val.parse::<usize>() {
                                threads = t.clamp(1, 16);
                                engine = ProEngine::new(threads, hash_mb);
                            }
                        } else if name == "hash" {
                            if let Ok(h) = val.parse::<usize>() {
                                hash_mb = h.clamp(8, 1024);
                                engine = ProEngine::new(threads, hash_mb);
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
                        "infinite" => {
                            limits.infinite = true;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
                stop_flag = Arc::new(AtomicBool::new(false));
                let sf = stop_flag.clone();
                let p_clone = pos.clone();
                let h_clone = history.clone();
                let mut eng = ProEngine::new(threads, hash_mb);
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
                            info.depth, info.multipv, score_str, info.nodes, info.nps, info.time_ms, pv_str.join(" ")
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
    let _ = &mut engine;
}
