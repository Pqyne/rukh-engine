use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn uci_handshake_and_search_return_bestmove() {
    let bin = env!("CARGO_BIN_EXE_rukh-engine");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("failed to spawn rukh-engine");

    {
        let stdin = child.stdin.as_mut().expect("failed to open stdin");
        stdin
            .write_all(b"uci\nisready\nposition startpos\ngo depth 1\nquit\n")
            .expect("failed to write commands");
    }

    let output = child.wait_with_output().expect("failed to read output");
    assert!(output.status.success(), "engine exited with non-zero status");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("uciok"), "missing uciok in output: {stdout}");
    assert!(stdout.contains("readyok"), "missing readyok in output: {stdout}");
    assert!(stdout.contains("bestmove "), "missing bestmove in output: {stdout}");
}
