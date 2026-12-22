use std::{
    io::Write,
    process::{Command, Stdio},
};
fn run(input: &str) -> String {
    let mut c = Command::new(env!("CARGO_BIN_EXE_tokenfoundry-core"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let o = c.wait_with_output().unwrap();
    if !o.status.success() {
        assert!(o.stdout.is_empty());
        return "error".into();
    }
    String::from_utf8(o.stdout).unwrap()
}
#[test]
fn retries_count() {
    assert_eq!(run("a 500 100 80 90 10 70 20 20\n"), "v1 a pass 500 30 2\n")
}
#[test]
fn abstains() {
    assert_eq!(run("b 20 80 0 10 2 81\n"), "v1 b review 20 2 1\n")
}
#[test]
fn overpaid() {
    assert_eq!(run("a 10 20 30 40 1 0\n"), "error")
}
#[test]
fn stops_on_success() {
    assert_eq!(run("a 10 30 0 20 1 30 1 29\n"), "error")
}
#[test]
fn partial() {
    assert_eq!(run("a 10 30 0 20 1 30\nbad\n"), "error")
}
#[test]
fn empty() {
    assert_eq!(run(""), "error")
}
