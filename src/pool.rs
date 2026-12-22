use serde_json::json;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
pub fn batch(port: &str, model: &str, width: &str, data: &str) -> Option<String> {
    let jobs: Vec<String> = serde_json::from_str(data).ok()?;
    let width = width.parse::<usize>().ok()?;
    let slots = std::env::var("TF_SLOTS")
        .unwrap_or_else(|_| "4".into())
        .parse::<usize>()
        .ok()?;
    if !(1..=4).contains(&width)
        || slots == 0
        || !(1..=64).contains(&jobs.len())
        || jobs.iter().any(|p| p.trim().is_empty())
        || port.parse::<u16>().ok()? == 0
        || model.trim().is_empty()
    {
        return None;
    }
    let n = width
        .min(slots)
        .min(jobs.len())
        .min(thread::available_parallelism().map_or(1, usize::from));
    let next = &AtomicUsize::new(0);
    let jobs = &jobs;
    let mut rows = thread::scope(|s| {
        let handles:Vec<_>=(0..n).map(|worker|s.spawn(move||{
 let mut rows=vec![];loop{let index=next.fetch_add(1,Ordering::Relaxed);let Some(job)=jobs.get(index) else{break};
 rows.push(json!({"index":index,"worker":worker,"attempt":1,"result":crate::gateway::infer(port,model,job)}));}rows
 })).collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker failed"))
            .collect::<Vec<_>>()
    });
    rows.sort_by_key(|r| r["index"].as_u64());
    serde_json::to_string(&rows).ok()
}
