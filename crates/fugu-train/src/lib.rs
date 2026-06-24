// OpenFugu — Apache-2.0. Gradient-free self-training of a TRINITY coordinator,
// faithful (in mechanism) to train/train_trinity.py.
//
// A synthetic, backbone-free world has 4 task domains and 4 workers; worker d is
// the specialist for domain d. A bias-free linear head maps a domain feature
// vector -> (worker, role) logits (exactly mini.py's head, scaled down). The
// only way to maximize reward is to route each domain to its specialist, so an
// optimizer that learns feature->worker routing climbs from chance (mean
// competence) toward optimal (specialist competence).
//
// (Index-based loops below are intentional: the indices are semantic domain /
// worker / coordinate ids, clearer than iterator adaptors for this matrix math.)
#![allow(clippy::needless_range_loop)]
//
// Optimizer: a (μ/μ_w, λ)-ES with cumulative step-size adaptation (CSA) and
// log-rank recombination weights. This is the ISOTROPIC LIMIT that
// docs/ARCHITECTURE.md §5.1 shows Fugu's sep-CMA-ES reduces to within its 60
// iterations (only the scalar σ moves materially; the covariance stays ≈ I).
// We label it as such rather than claiming a bit-for-bit pycma reproduction.

pub const N_DOMAINS: usize = 4;
pub const N_WORKERS: usize = 4;
pub const N_ROLES: usize = 3;
pub const FEAT_DIM: usize = 16;
pub const HEAD_ROWS: usize = N_WORKERS + N_ROLES; // 7
pub const PARAM_DIM: usize = HEAD_ROWS * FEAT_DIM; // 112

// ---- tiny deterministic RNG (splitmix64 + Box-Muller) -----------------------
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed ^ 0x9E37_79B9_7F4A_7C15, spare: None }
    }
    fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform in [lo, hi)
    pub fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    /// integer in [0, n)
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// standard normal (Box-Muller, cached spare)
    pub fn gaussian(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = (self.uniform()).max(1e-12);
        let u2 = self.uniform();
        let mag = (-2.0 * u1.ln()).sqrt();
        let two_pi = std::f64::consts::TAU;
        self.spare = Some(mag * (two_pi * u2).sin());
        mag * (two_pi * u2).cos()
    }
}

// ---- the mock world ---------------------------------------------------------
pub struct MockWorld {
    pub domain_feat: Vec<[f64; FEAT_DIM]>,           // [N_DOMAINS]
    pub competence: [[f64; N_DOMAINS]; N_WORKERS],   // competence[w][d]
    pub optimal: f64,
    pub chance: f64,
}

impl MockWorld {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut domain_feat = vec![[0.0; FEAT_DIM]; N_DOMAINS];
        for d in 0..N_DOMAINS {
            for f in 0..FEAT_DIM {
                domain_feat[d][f] = rng.gaussian();
            }
        }
        let mut competence = [[0.0; N_DOMAINS]; N_WORKERS];
        for w in 0..N_WORKERS {
            for d in 0..N_DOMAINS {
                competence[w][d] = rng.uniform_range(0.15, 0.35);
            }
        }
        for d in 0..N_WORKERS.min(N_DOMAINS) {
            competence[d][d] = rng.uniform_range(0.85, 0.97); // specialist
        }
        let optimal = (0..N_DOMAINS).map(|d| competence[d][d]).sum::<f64>() / N_DOMAINS as f64;
        let chance = competence.iter().flatten().sum::<f64>() / (N_WORKERS * N_DOMAINS) as f64;
        MockWorld { domain_feat, competence, optimal, chance }
    }

    pub fn sample_task(&self, rng: &mut Rng) -> (usize, [f64; FEAT_DIM]) {
        let d = rng.below(N_DOMAINS);
        let mut feat = self.domain_feat[d];
        for f in feat.iter_mut() {
            *f += 0.15 * rng.gaussian();
        }
        (d, feat)
    }

    pub fn solve(&self, domain: usize, worker: usize, rng: &mut Rng) -> f64 {
        let p = self.competence[worker % N_WORKERS][domain];
        if rng.uniform() < p {
            1.0
        } else {
            0.0
        }
    }
}

/// Bias-free linear head: logits = W @ feat; argmax over workers / roles.
/// Faithful to mini.py route (worker = agent, role split).
pub fn route(head: &[f64], feat: &[f64; FEAT_DIM]) -> (usize, usize) {
    debug_assert_eq!(head.len(), PARAM_DIM);
    let mut logits = [0.0f64; HEAD_ROWS];
    for (r, lo) in logits.iter_mut().enumerate() {
        let row = &head[r * FEAT_DIM..(r + 1) * FEAT_DIM];
        *lo = row.iter().zip(feat).map(|(a, b)| a * b).sum();
    }
    let worker = argmax(&logits[..N_WORKERS]);
    let role = argmax(&logits[N_WORKERS..]);
    (worker, role)
}

fn argmax(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate() {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

/// Mean terminal reward over `n_tasks` — the fitness J(θ) (paper eq.3).
pub fn evaluate(head: &[f64], world: &MockWorld, n_tasks: usize, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let mut total = 0.0;
    for _ in 0..n_tasks {
        let (domain, feat) = world.sample_task(&mut rng);
        let (worker, _role) = route(head, &feat);
        total += world.solve(domain, worker, &mut rng);
    }
    total / n_tasks as f64
}

// ---- (μ/μ_w, λ)-ES with cumulative step-size adaptation ---------------------
pub struct EsResult {
    pub best_vec: Vec<f64>,
    pub best_fit: f64,
    pub history: Vec<f64>, // best fitness per logged iter
}

pub struct TrainConfig {
    pub iters: usize,
    pub sigma0: f64,
    pub n_tasks: usize,
    pub repeats: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { iters: 60, sigma0: 0.3, n_tasks: 64, repeats: 4, seed: 42 }
    }
}

/// Mix a seed with a domain tag so independent uses (world / search / held-out)
/// never share a raw stream (splitmix64 avalanche).
fn mix(seed: u64, tag: u64) -> u64 {
    let mut z = seed.wrapping_add(tag.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn train(world: &MockWorld, cfg: &TrainConfig) -> EsResult {
    assert!(cfg.repeats > 0 && cfg.n_tasks > 0, "repeats and n_tasks must be > 0");
    let n = PARAM_DIM;
    let nf = n as f64;
    // population & recombination (Hansen's defaults)
    let lambda = 4 + (3.0 * nf.ln()).floor() as usize; // 18 at n=112
    let mu = lambda / 2;
    let raw_w: Vec<f64> = (1..=mu).map(|i| (mu as f64 + 0.5).ln() - (i as f64).ln()).collect();
    let wsum: f64 = raw_w.iter().sum();
    let weights: Vec<f64> = raw_w.iter().map(|w| w / wsum).collect();
    let mueff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    // CSA constants
    let c_sigma = (mueff + 2.0) / (nf + mueff + 5.0);
    let d_sigma = 1.0
        + 2.0 * (0.0_f64).max(((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0)
        + c_sigma;
    let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

    let mut mean = vec![0.0f64; n]; // identity-ish start (offsets+1 -> 0)
    let mut sigma = cfg.sigma0;
    let mut p_sigma = vec![0.0f64; n];
    let mut rng = Rng::new(mix(cfg.seed, 0xE5)); // sampling stream (search namespace)

    // best is selected by a LARGE held-out evaluation of the mean — NOT the noisy
    // max of candidate fits (which biases upward; that caused a >100% gap).
    let heldout = |vec: &[f64]| -> f64 {
        let big = (cfg.n_tasks * 8).max(512);
        evaluate(vec, world, big, mix(cfg.seed, 0x4017))
    };
    let mut best_vec = mean.clone();
    let mut best_fit = heldout(&mean);
    let mut history = Vec::new();

    for it in 0..cfg.iters {
        // sample λ candidates: x = m + σ z, z ~ N(0, I)
        let mut zs = vec![vec![0.0f64; n]; lambda];
        let mut fits = vec![0.0f64; lambda];
        for k in 0..lambda {
            for j in 0..n {
                zs[k][j] = rng.gaussian();
            }
            let cand: Vec<f64> = (0..n).map(|j| mean[j] + sigma * zs[k][j]).collect();
            // average over repeats with common random numbers per gen (variance
            // reduction): all candidates this gen share the same task seeds.
            let mut r = 0.0;
            for rep in 0..cfg.repeats {
                r += evaluate(&cand, world, cfg.n_tasks, mix(cfg.seed, (it * 1000 + rep) as u64));
            }
            fits[k] = r / cfg.repeats as f64; // ranking only — not reported as quality
        }
        // rank by fitness, descending (maximize reward)
        let mut order: Vec<usize> = (0..lambda).collect();
        order.sort_by(|&a, &b| fits[b].partial_cmp(&fits[a]).unwrap());
        // weighted recombination of the top μ z-steps
        let mut z_w = vec![0.0f64; n];
        for i in 0..mu {
            let k = order[i];
            for j in 0..n {
                z_w[j] += weights[i] * zs[k][j];
            }
        }
        // move the mean, update the step-size path + σ (CSA)
        for j in 0..n {
            mean[j] += sigma * z_w[j];
        }
        let cs = (c_sigma * (2.0 - c_sigma) * mueff).sqrt();
        for j in 0..n {
            p_sigma[j] = (1.0 - c_sigma) * p_sigma[j] + cs * z_w[j];
        }
        let ps_norm = p_sigma.iter().map(|x| x * x).sum::<f64>().sqrt();
        sigma *= ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp();

        // score the (denoised) mean point on held-out tasks; keep the best mean
        let mean_fit = heldout(&mean);
        if mean_fit > best_fit {
            best_fit = mean_fit;
            best_vec = mean.clone();
        }
        if it % 5 == 0 || it == cfg.iters - 1 {
            history.push(best_fit);
        }
    }
    EsResult { best_vec, best_fit, history }
}

/// Mean reward if EVERY task is sent to a single fixed worker — the baseline a
/// non-routing "just use one model" system gets.
pub fn eval_fixed_worker(world: &MockWorld, worker_id: usize, n_tasks: usize, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let mut total = 0.0;
    for _ in 0..n_tasks {
        let (domain, _feat) = world.sample_task(&mut rng);
        total += world.solve(domain, worker_id, &mut rng);
    }
    total / n_tasks as f64
}

/// The single best worker (highest average competence across domains) and its
/// average — the strongest "best single model" baseline routing must beat.
pub fn best_single_worker(world: &MockWorld) -> (usize, f64) {
    let mut best = (0usize, f64::MIN);
    for w in 0..N_WORKERS {
        let avg = (0..N_DOMAINS).map(|d| world.competence[w][d]).sum::<f64>() / N_DOMAINS as f64;
        if avg > best.1 {
            best = (w, avg);
        }
    }
    best
}

/// How many domains the learned head routes to their specialist (worker == domain).
pub fn specialist_hits(head: &[f64], world: &MockWorld) -> usize {
    (0..N_DOMAINS)
        .filter(|&d| route(head, &world.domain_feat[d]).0 == d)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_has_specialists() {
        let w = MockWorld::new(42);
        for d in 0..N_DOMAINS {
            // specialist d must be the best worker for domain d
            let best = (0..N_WORKERS).max_by(|&a, &b| {
                w.competence[a][d].partial_cmp(&w.competence[b][d]).unwrap()
            }).unwrap();
            assert_eq!(best, d, "domain {d} specialist");
        }
        assert!(w.optimal > w.chance + 0.3, "optimal {} vs chance {}", w.optimal, w.chance);
    }

    #[test]
    fn es_learns_optimal_routing() {
        let world = MockWorld::new(42);
        let cfg = TrainConfig::default();
        let res = train(&world, &cfg);
        let hits = specialist_hits(&res.best_vec, &world);
        // the ES must route every domain to its specialist, and reach most of the
        // chance->optimal gap
        let gap = (res.best_fit - world.chance) / (world.optimal - world.chance);
        assert_eq!(hits, N_DOMAINS, "routed {hits}/{N_DOMAINS} to specialist");
        assert!(gap > 0.8, "only {:.0}% of the way (reward {:.3})", gap * 100.0, res.best_fit);
    }

    #[test]
    fn routing_beats_best_single_model() {
        // the central Fugu claim: per-question routing > the best single worker
        let world = MockWorld::new(42);
        let res = train(&world, &TrainConfig::default());
        let (bw, _) = best_single_worker(&world);
        let best_single = eval_fixed_worker(&world, bw, 4000, 999);
        let routed = evaluate(&res.best_vec, &world, 4000, 999);
        assert!(routed > best_single * 1.3, "routed {routed} vs best_single {best_single}");
    }

    #[test]
    fn reproducible_given_seed() {
        let world = MockWorld::new(7);
        let a = train(&world, &TrainConfig { seed: 1, ..Default::default() });
        let b = train(&world, &TrainConfig { seed: 1, ..Default::default() });
        assert_eq!(a.best_fit, b.best_fit);
        assert_eq!(a.best_vec, b.best_vec);
    }
}
