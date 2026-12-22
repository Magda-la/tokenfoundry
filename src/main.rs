use std::{
    collections::HashSet,
    io::{self, Read},
};
fn number(s: &str) -> Option<u64> {
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}
fn process(input: &str) -> Option<String> {
    let mut ids = HashSet::new();
    let mut output = String::new();
    for line in input.lines() {
        let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
        let [id, base, total, paid, limit, pairs @ ..] = fields.as_slice() else {
            return None;
        };
        if id.len() > 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            || !ids.insert(*id)
        {
            return None;
        }
        let base = number(base)?;
        let due = number(total)?.checked_sub(number(paid)?)?;
        let limit = number(limit)?;
        if !matches!(pairs.len(), 2 | 4 | 6 | 8) {
            return None;
        }
        let mut spend = 0u64;
        let mut passed = false;
        for pair in pairs.chunks_exact(2) {
            if passed {
                return None;
            }
            spend = spend.checked_add(number(pair[0])?)?;
            if spend > limit {
                return None;
            }
            passed = number(pair[1])? == due;
        }
        let verdict = if passed { "pass" } else { "review" };
        let attempts = pairs.len() / 2;
        output.push_str(&format!("v1 {id} {verdict} {base} {spend} {attempts}\n"));
    }
    (!ids.is_empty()).then_some(output)
}
mod gateway;
mod pool;
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut data = String::new();
    if io::stdin().take(1048577).read_to_string(&mut data).is_ok()
        && data.len() <= 1048576
        && let Some(out) = match args.as_slice() {
            [] => process(&data),
            [cmd, port, model] if cmd == "infer" => {
                gateway::infer(port, model, &data).map(|v| format!("{v}\n"))
            }
            [cmd, port, model, width] if cmd == "pool" => pool::batch(port, model, width, &data),
            _ => None,
        }
    {
        print!("{out}");
        return;
    }
    eprintln!("Request refused: check arguments, local server or input format");
    std::process::exit(2)
}
