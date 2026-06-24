// OpenFugu — Apache-2.0. The central Fugu claim, measured: does per-question
// ROUTING beat the best single model? Mirrors eval/eval_orchestration.py.
//
// Setup (mock, reproducible, offline): N domains, N workers, worker d is the
// specialist for domain d. We train the router (ES), then compare on held-out
// tasks: trained routing vs the best single worker (sent every task) vs random.
// Orchestration is only worth it if routed >> best-single.

use fugu_train::{
    best_single_worker, eval_fixed_worker, evaluate, train, MockWorld, TrainConfig, N_WORKERS,
};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seed: u64 = arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let n_eval: usize = arg(&args, "--n-eval").and_then(|s| s.parse().ok()).unwrap_or(4000);

    let world = MockWorld::new(seed);
    println!("[eval] training the router (ES) …");
    let res = train(&world, &TrainConfig { seed, ..Default::default() });

    // held-out evaluation seed, separate from training
    let eval_seed = seed.wrapping_mul(0x9E37_79B9).wrapping_add(1);

    // 1) trained routing (per-question)
    let routed = evaluate(&res.best_vec, &world, n_eval, eval_seed);

    // 2) best single worker (every task -> the strongest single model)
    let (bw, bw_avg) = best_single_worker(&world);
    let best_single = eval_fixed_worker(&world, bw, n_eval, eval_seed);

    // 3) every worker, for context
    let per_worker: Vec<f64> = (0..N_WORKERS)
        .map(|w| eval_fixed_worker(&world, w, n_eval, eval_seed))
        .collect();

    // 4) random routing = chance
    let random = world.chance;

    println!("\n[eval] held-out accuracy on {n_eval} tasks:");
    for (w, acc) in per_worker.iter().enumerate() {
        let star = if w == bw { "  <- best single" } else { "" };
        println!("  single worker {w}: {:.3}{star}", acc);
    }
    println!("  ----");
    println!("  random routing  : {random:.3}");
    println!("  best single     : {best_single:.3}  (worker {bw}, avg competence {bw_avg:.3})");
    println!("  TRAINED ROUTING : {routed:.3}");

    let lift = (routed - best_single) / best_single * 100.0;
    println!(
        "\n[result] routing beats the best single model by {:+.0}%  ({:.3} vs {:.3})",
        lift, routed, best_single
    );
    println!(
        "\n[honesty] This is a SYNTHETIC sanity check, not a real-LLM benchmark. The\n  \
         mock world is deliberately separable (specialist competence ~0.85-0.97 vs\n  \
         off-specialty ~0.15-0.35), so a large lift is expected and does NOT by itself\n  \
         prove orchestration helps real models. It validates that the routing MECHANISM\n  \
         learns to exploit per-domain skill — the same claim eval_orchestration.py makes.\n  \
         A real benchmark needs a task set with ground-truth answers + real workers."
    );
    if routed > best_single {
        println!("PASS — routing exploits per-domain specialists (mock)");
    } else {
        println!("FAIL — routing did not beat the best single worker");
        std::process::exit(1);
    }
}
