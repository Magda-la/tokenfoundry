use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    process::{Command, Output, Stdio},
    thread,
    time::Duration,
};
fn call(status: &'static str, body: Value) -> Output {
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = socket.local_addr().unwrap().port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tokenfoundry-core"))
        .args(["infer", &port.to_string(), "sample"])
        .env_remove("TF_KEY")
        .env("http_proxy", "http://127.0.0.1:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"Say blue").unwrap();
    let worker = thread::spawn(move || {
        let (mut s, _) = socket.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut r = BufReader::new(&s);
        let mut len = 0;
        for line in r.by_ref().lines() {
            let l = line.unwrap();
            if l.is_empty() {
                break;
            }
            if l.starts_with("POST") {
                assert!(l.contains("/v1/chat/completions "));
            }
            if let Some(v) = l.to_lowercase().strip_prefix("content-length: ") {
                len = v.parse().unwrap()
            }
        }
        let mut data = vec![0; len];
        r.read_exact(&mut data).unwrap();
        let v: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(v["messages"][0]["content"], "Say blue");
        assert_eq!(v["model"], "sample");
        let b = body.to_string();
        write!(
            s,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
        .unwrap();
    });
    let out = child.wait_with_output().unwrap();
    worker.join().unwrap();
    out
}
fn reply() -> Value {
    json!({"model":"sample","choices":[{"finish_reason":"stop","message":{"content":"blue"}}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}})
}
#[test]
fn rejects_bad_responses() {
    let mut bad = reply();
    bad["choices"][0]["finish_reason"] = json!("length");
    for out in [
        call("200 OK", bad),
        call("302 Found", reply()),
        call("500 Error", reply()),
    ] {
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
    }
}
#[test]
fn local_answer() {
    let out = call("200 OK", reply());
    assert!(out.status.success());
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result["answer"], "blue");
}
#[test]
fn meters() {
    let out = call("200 OK", reply());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["usage"], reply()["usage"]);
    assert!(v["elapsed_ms"].is_u64());
}
#[test]
fn invalid_counts_never_emit_an_answer() {
    for usage in [
        Value::Null,
        json!({"prompt_tokens":7,"completion_tokens":2,"total_tokens":8}),
        json!({"prompt_tokens":7,"completion_tokens":-2,"total_tokens":5}),
        json!({"prompt_tokens":u64::MAX,"completion_tokens":1,"total_tokens":0}),
        json!({"prompt_tokens":1,"completion_tokens":2}),
    ] {
        let mut body = reply();
        body["usage"] = usage;
        let out = call("200 OK", body);
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
    }
}
