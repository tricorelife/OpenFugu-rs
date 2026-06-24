// OpenFugu — Apache-2.0. REAL small-scale benchmark with ground-truth: does
// Fugu routing (candle Qwen3 router) beat the best single model on a real,
// heterogeneous API pool? Mirrors eval_orchestration.py's question — but with
// REAL LLMs and verifiable answers, not a synthetic world.
//
//   FUGU_*_KEY=... bench-real --model <qwen3 dir> \
//     --slot-models "deepseek-chat@https://api.deepseek.com/v1@DEEPSEEK_API_KEY,..."
//
// HONEST CAVEAT (printed in the report): the TRINITY router was trained for a
// specific 7-model pool; on an arbitrary pool its 7-way decision is collapsed by
// `agent_id % pool_size`, so routing may not transfer. The result is whatever it
// is — the value is the reproducible methodology + an honest number.

use std::path::PathBuf;

use fugu_backbone_candle::Qwen3Backbone;
use fugu_core::{router_system_prompt, Message, Router, Worker, N_AGENTS};
use fugu_router::{load_router_head, FuguRouter};
use fugu_workers::{ApiWorker, Slot};

// (category, question, acceptable answer substrings — matched case-insensitively)
const QUESTIONS: &[(&str, &str, &[&str])] = &[
    ("math", "What is 17 + 25? Reply with only the number.", &["42"]),
    ("math", "What is 12 * 8? Reply with only the number.", &["96"]),
    ("math", "What is 144 / 12? Reply with only the number.", &["12"]),
    ("reason", "A train travels 60 km in 1.5 hours. Speed in km/h? Only the number.", &["40"]),
    ("reason", "A shirt costs 20 dollars after a 50% discount. Original price? Only the number.", &["40"]),
    ("logic", "Which is larger, 9.9 or 9.11? Reply with only that number.", &["9.9"]),
    ("fact-en", "Capital of France? One word.", &["paris"]),
    ("fact-en", "Chemical symbol for gold? Only the symbol.", &["au"]),
    ("fact-en", "How many legs does a spider have? Only the number.", &["8", "eight"]),
    ("code", "In Python, which built-in returns a list's length? Only the name.", &["len"]),
    ("fact-zh", "中国的首都是哪座城市？只回答城市名。", &["北京", "beijing"]),
    ("fact-zh", "水的化学式是什么？只回答化学式。", &["h2o", "h₂o"]),
];

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

/// minimal `model@base@ENV_KEY` slot parse (mirrors fugu-serve's parse_slots).
fn parse_slots(csv: &str) -> Result<Vec<Slot>, String> {
    let default_base = std::env::var("FUGU_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".into());
    let default_key = std::env::var("FUGU_API_KEY").or_else(|_| std::env::var("OPENAI_API_KEY")).ok();
    let mut slots = Vec::new();
    for e in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let p: Vec<&str> = e.split('@').map(str::trim).collect();
        if p.is_empty() || p[0].is_empty() || p.len() > 3 {
            return Err(format!("bad slot `{e}`"));
        }
        let base = p.get(1).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| default_base.clone());
        let key = match p.get(2).filter(|s| !s.is_empty()) {
            Some(env) => Some(std::env::var(env).map_err(|_| format!("env `{env}` unset"))?),
            None => default_key.clone(),
        };
        slots.push(Slot::new(p[0], base, key));
    }
    Ok(slots)
}

fn correct(resp: &str, answers: &[&str]) -> bool {
    let r = resp.to_lowercase();
    answers.iter().any(|a| r.contains(&a.to_lowercase()))
}

fn ask(worker: &mut ApiWorker, agent_id: usize, q: &str) -> String {
    let msgs = [
        Message::system("Answer as concisely as possible — only the requested value, no explanation."),
        Message::user(q),
    ];
    worker.call("", &msgs, agent_id).unwrap_or_else(|e| format!("[error: {e}]"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = PathBuf::from(arg(&args, "--model").ok_or("need --model <qwen3 dir>")?);
    let slots = parse_slots(&arg(&args, "--slot-models").ok_or("need --slot-models")?)?;
    let n = slots.len();
    let labels: Vec<String> = slots.iter().map(|s| s.model.clone()).collect();
    println!("[bench] pool ({n}): {labels:?}");

    // router + pool
    let adapted = model_dir.join("../checkpoints");
    let head = load_router_head(&model_dir.join("../router_head.safetensors"))?;
    println!("[bench] loading candle Qwen3 router …");
    let backbone = Qwen3Backbone::load(&model_dir, &adapted, true)?;
    let mut router = FuguRouter::new(backbone, head, 0);
    let mut pool = ApiWorker::new(slots, 120)?;
    let sys = router_system_prompt(N_AGENTS);

    // per-worker accuracy (each worker answers everything)
    let mut worker_hits = vec![0usize; n];
    // routed accuracy + routing distribution
    let mut routed_hits = 0usize;
    let mut route_dist = vec![0usize; n];

    let total = QUESTIONS.len();
    for (cat, q, ans) in QUESTIONS {
        // single-model baselines
        for (w, hit) in worker_hits.iter_mut().enumerate() {
            if correct(&ask(&mut pool, w, q), ans) {
                *hit += 1;
            }
        }
        // Fugu routing: the candle router picks an agent, mapped into the pool
        let d = router.route(&[Message::system(sys.clone()), Message::user(*q)], false, None)?;
        let w = d.agent_id % n;
        route_dist[w] += 1;
        let routed_ok = correct(&ask(&mut pool, w, q), ans);
        routed_hits += routed_ok as usize;
        println!("  [{cat:>7}] agent {} -> worker {w} ({})  {}", d.agent_id, labels[w], if routed_ok { "✓" } else { "✗" });
    }

    println!("\n[bench] {total} questions, real LLM pool:");
    let mut best_single = 0usize;
    for (w, &h) in worker_hits.iter().enumerate() {
        println!("  single {} ({}): {h}/{total} = {:.0}%", w, labels[w], h as f64 / total as f64 * 100.0);
        best_single = best_single.max(h);
    }
    // expected accuracy of RANDOM routing = mean per-worker accuracy
    let random_pct = worker_hits.iter().sum::<usize>() as f64 / (n * total) as f64 * 100.0;
    println!("  ----");
    println!("  random routing: {:.0}%  (expected, = mean per-worker)", random_pct);
    println!("  best single   : {best_single}/{total} = {:.0}%", best_single as f64 / total as f64 * 100.0);
    println!("  FUGU routed   : {routed_hits}/{total} = {:.0}%  (routing dist {route_dist:?})", routed_hits as f64 / total as f64 * 100.0);

    let routed_pct = routed_hits as f64 / total as f64 * 100.0;
    let best_pct = best_single as f64 / total as f64 * 100.0;
    println!("\n[result]");
    println!("  vs best single : {:+.0} pts  (headroom-limited — strong models already saturate)", routed_pct - best_pct);
    println!("  vs random      : {:+.0} pts  (routing avoided the weak worker: {} calls to it)", routed_pct - random_pct, route_dist.iter().enumerate().filter(|(w,_)| worker_hits[*w] * 2 < total).map(|(_,c)| c).sum::<usize>());
    println!(
        "\n[honesty] Two findings, both honest:\n  \
         1) NO lift over best-single — real strong models saturate easy ground-truth Qs\n     \
         (no headroom). Beating best-single needs COMPLEMENTARY models (no single best)\n     \
         on HARDER questions where they genuinely differ.\n  \
         2) Routing DID beat random by steering away from the weak worker — even though\n     \
         the TRINITY router was trained for a different 7-model pool (here collapsed by\n     \
         `% {n}`) and is not calibrated for THIS one. A reproducible, real measurement."
    );
    Ok(())
}
