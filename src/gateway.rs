use serde_json::{Value, json};
use std::time::Duration;
pub fn infer(port: &str, model: &str, prompt: &str) -> Option<Value> {
    let port = port.parse::<u16>().ok()?;
    if port == 0 || model.trim().is_empty() || prompt.trim().is_empty() {
        return None;
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(90)))
        .build()
        .into();
    let body = json!({"model":model,"messages":[{"role":"user","content":prompt}],"stream":false,"temperature":0,"max_tokens":256});
    let mut req = agent
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .header("Content-Type", "application/json");
    if let Ok(key) = std::env::var("TF_KEY") {
        if key.is_empty() || key.contains(char::is_whitespace) {
            return None;
        }
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let start = std::time::Instant::now();
    let mut response = req.send(body.to_string().as_bytes()).ok()?;
    if response.status() != 200 {
        return None;
    }
    let bytes = response
        .body_mut()
        .with_config()
        .limit(1048576)
        .read_to_vec()
        .ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let [choice] = value["choices"].as_array()?.as_slice() else {
        return None;
    };
    let answer = choice["message"]["content"].as_str()?;
    if answer.trim().is_empty() || value["model"] != model || choice["finish_reason"] != "stop" {
        return None;
    }
    let usage = &value["usage"];
    let input = usage["prompt_tokens"].as_u64()?;
    let output = usage["completion_tokens"].as_u64()?;
    let total = usage["total_tokens"].as_u64()?;
    if input == 0 || output == 0 || input.checked_add(output)? != total {
        return None;
    }
    Some(
        json!({"model":model,"answer":answer,"usage":{"prompt_tokens":input,"completion_tokens":output,"total_tokens":total},"elapsed_ms":start.elapsed().as_millis()}),
    )
}
