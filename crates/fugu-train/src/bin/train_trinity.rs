// OpenFugu — Apache-2.0. Self-train a TRINITY coordinator (mock, gradient-free).
// Mirrors `python train/train_trinity.py`: an ES learns feature->specialist
// routing; reward climbs chance -> optimal. Runs anywhere, no GPU/API.

use fugu_train::{specialist_hits, train, MockWorld, TrainConfig, N_DOMAINS};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seed: u64 = arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let iters: usize = arg(&args, "--iters").and_then(|s| s.parse().ok()).unwrap_or(60);

    let world = MockWorld::new(seed);
    let cfg = TrainConfig { iters, seed, ..Default::default() };
    println!(
        "[trinity-train] PARAM_DIM=112  iters={iters}  chance={:.3}  optimal={:.3}",
        world.chance, world.optimal
    );

    let res = train(&world, &cfg);
    for (i, &h) in res.history.iter().enumerate() {
        let it = i * 5;
        let gap = (h - world.chance) / (world.optimal - world.chance);
        println!("[iter {it:3}] best_reward={h:.3}  ({:.0}% of chance->optimal)", gap * 100.0);
    }

    println!("\n[learned routing] domain -> chosen worker (specialist is domain==worker):");
    let mut correct = 0;
    for d in 0..N_DOMAINS {
        let (w, _) = fugu_train::route(&res.best_vec, &world.domain_feat[d]);
        let ok = w == d;
        correct += ok as usize;
        println!("  domain {d}: -> worker {w}  {}", if ok { "OK (specialist)" } else { "miss" });
    }
    let hits = specialist_hits(&res.best_vec, &world);
    println!(
        "[result] routed {hits}/{N_DOMAINS} domains to their specialist; \
         final reward {:.3} vs chance {:.3} / optimal {:.3}",
        res.best_fit, world.chance, world.optimal
    );
    if correct == N_DOMAINS {
        println!("PASS — ES self-trained the coordinator to optimal routing");
    } else {
        println!("FAIL — did not reach optimal routing");
        std::process::exit(1);
    }
}
