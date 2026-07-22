//! Backbone-free TRINITY router training in the synthetic OpenFugu world.
//!
//! This is the Rust counterpart of upstream `train/train_trinity.py`: four
//! task domains are represented by fixed 16-dimensional feature signatures,
//! and each of four workers specializes in exactly one domain.  A bias-free
//! linear head emits four worker logits followed by three role logits.  The
//! existing separable CMA-ES optimizer learns the 112 head weights using only
//! terminal rewards from the synthetic worker pool.

use super::{CmaOptions, SepCmaEs};
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::{Rng, SeedableRng};
use ndarray_rand::rand_distr::StandardNormal;

/// Number of synthetic task domains (math, code, facts, and reasoning).
pub const MOCK_DOMAIN_COUNT: usize = 4;
/// Number of workers in the synthetic pool.
pub const MOCK_WORKER_COUNT: usize = 4;
/// Number of TRINITY roles (worker, thinker, and verifier).
pub const MOCK_ROLE_COUNT: usize = 3;
/// Dimensionality of the synthetic backbone feature vector.
pub const MOCK_FEATURE_DIM: usize = 16;
/// Number of rows in the bias-free split routing head.
pub const MOCK_HEAD_ROWS: usize = MOCK_WORKER_COUNT + MOCK_ROLE_COUNT;
/// Number of trainable parameters in the synthetic routing head.
pub const MOCK_HEAD_DIM: usize = MOCK_HEAD_ROWS * MOCK_FEATURE_DIM;

type Feature = [f64; MOCK_FEATURE_DIM];

/// Configuration for [`train_mock_router`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MockTrainOptions {
    /// Number of sep-CMA-ES generations.
    pub iterations: usize,
    /// Initial global CMA-ES step size.
    pub sigma0: f64,
    /// Number of synthetic tasks in one candidate evaluation.
    pub tasks_per_repeat: usize,
    /// Number of repeated evaluations averaged for each candidate.
    pub repeats: usize,
    /// Seed shared by world construction, CMA-ES, and rollout seed derivation.
    pub seed: u64,
}

impl Default for MockTrainOptions {
    fn default() -> Self {
        Self {
            iterations: 60,
            sigma0: 0.3,
            tasks_per_repeat: 64,
            repeats: 4,
            seed: 42,
        }
    }
}

/// Deterministic summary returned by [`train_mock_router`].
#[derive(Debug, Clone, PartialEq)]
pub struct MockTrainingResult {
    /// Best bias-free split-head vector, with length [`MOCK_HEAD_DIM`].
    pub best_head: Vec<f64>,
    /// Noise-free expected reward of `best_head` on the four domain signatures.
    pub best_reward: f64,
    /// Expected reward of uniformly random worker routing in this world.
    pub chance_reward: f64,
    /// Expected reward from routing every domain to its specialist.
    pub optimal_reward: f64,
    /// Worker selected for each domain's noise-free feature signature.
    pub learned_workers: Vec<usize>,
    /// Role selected for each domain's noise-free feature signature.
    pub learned_roles: Vec<usize>,
    /// Number of domains routed to their specialist (`worker == domain`).
    pub specialist_hits: usize,
    /// Best noise-free reward after initialization and after every generation.
    pub reward_history: Vec<f64>,
    /// Number of CMA-ES generations completed.
    pub iterations_completed: usize,
}

/// Synthetic task distribution and specialist worker pool.
///
/// Off-diagonal competence is sampled from `0.15..0.35`; diagonal specialist
/// competence is sampled from `0.85..0.97`.  Thus worker `d` is unambiguously
/// the best worker for domain `d`, exactly as in the upstream mock harness.
#[derive(Debug, Clone)]
struct MockWorld {
    domain_features: [Feature; MOCK_DOMAIN_COUNT],
    competence: [[f64; MOCK_DOMAIN_COUNT]; MOCK_WORKER_COUNT],
    chance_reward: f64,
    optimal_reward: f64,
}

impl MockWorld {
    fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let domain_features =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.sample::<f64, _>(StandardNormal)));

        let mut competence =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.gen_range(0.15..0.35)));
        for (domain, row) in competence.iter_mut().enumerate() {
            row[domain] = rng.gen_range(0.85..0.97);
        }

        let chance_reward = competence.iter().flatten().sum::<f64>()
            / (MOCK_WORKER_COUNT * MOCK_DOMAIN_COUNT) as f64;
        let optimal_reward = competence
            .iter()
            .enumerate()
            .map(|(domain, row)| row[domain])
            .sum::<f64>()
            / MOCK_DOMAIN_COUNT as f64;

        Self {
            domain_features,
            competence,
            chance_reward,
            optimal_reward,
        }
    }

    fn sample_task(&self, rng: &mut StdRng) -> (usize, Feature) {
        let domain = rng.gen_range(0..MOCK_DOMAIN_COUNT);
        let mut feature = self.domain_features[domain];
        for value in &mut feature {
            *value += 0.15 * rng.sample::<f64, _>(StandardNormal);
        }
        (domain, feature)
    }

    fn solve(&self, domain: usize, worker: usize, rng: &mut StdRng) -> f64 {
        let probability = self.competence[worker % MOCK_WORKER_COUNT][domain];
        f64::from(rng.gen::<f64>() < probability)
    }

    fn expected_routing_reward(&self, head: &[f64]) -> f64 {
        self.domain_features
            .iter()
            .enumerate()
            .map(|(domain, feature)| {
                let (worker, _) = route(head, feature);
                self.competence[worker][domain]
            })
            .sum::<f64>()
            / MOCK_DOMAIN_COUNT as f64
    }
}

/// Train the mock TRINITY routing head with separable CMA-ES.
///
/// Every candidate in a generation receives the same rollout seeds (common
/// random numbers), and each score is averaged over `repeats`.  This mirrors
/// upstream's `seed + iteration * 1000 + repeat` schedule and makes training
/// exactly reproducible for a fixed [`MockTrainOptions::seed`].
///
/// # Panics
///
/// Panics when `sigma0` is not positive and finite, or when either
/// `tasks_per_repeat` or `repeats` is zero.
pub fn train_mock_router(options: MockTrainOptions) -> MockTrainingResult {
    assert!(
        options.sigma0.is_finite() && options.sigma0 > 0.0,
        "mock training sigma0 must be positive and finite"
    );
    assert!(
        options.tasks_per_repeat > 0,
        "mock training tasks_per_repeat must be greater than zero"
    );
    assert!(
        options.repeats > 0,
        "mock training repeats must be greater than zero"
    );

    let world = MockWorld::new(options.seed);
    let initial_head = vec![0.0; MOCK_HEAD_DIM];
    let mut optimizer = SepCmaEs::new(
        initial_head.clone(),
        options.sigma0,
        CmaOptions {
            seed: options.seed,
            ..CmaOptions::default()
        },
    );

    let validation_task_count = options.tasks_per_repeat.saturating_mul(8).max(512);
    let validation_seed = options.seed ^ 0xA5A5_D3C4_9E37_79B9;
    let mut best_head = initial_head;
    let mut best_validation_reward =
        evaluate(&best_head, &world, validation_task_count, validation_seed);
    let mut best_reward = world.expected_routing_reward(&best_head);
    let mut reward_history = Vec::with_capacity(options.iterations + 1);
    reward_history.push(best_reward);

    for iteration in 0..options.iterations {
        let candidates = optimizer
            .ask()
            .expect("fresh mock-training generation must be sampleable");

        let evaluations = candidates
            .iter()
            .cloned()
            .map(|candidate| {
                let reward = (0..options.repeats)
                    .map(|repeat| {
                        evaluate(
                            candidate.parameters(),
                            &world,
                            options.tasks_per_repeat,
                            rollout_seed(options.seed, iteration, repeat),
                        )
                    })
                    .sum::<f64>()
                    / options.repeats as f64;
                // SepCmaEs minimizes, while terminal reward is maximized.
                (candidate, -reward)
            })
            .collect::<Vec<_>>();

        optimizer
            .tell(&evaluations)
            .expect("finite mock rewards must form a valid CMA-ES generation");

        // The Bernoulli rollout score is intentionally used for CMA ranking.
        // Compare the generation winner and updated distribution mean on one
        // larger, fixed held-out task set. This keeps incumbent selection based
        // exclusively on terminal rewards without reporting a lucky search
        // batch as learned quality.
        let generation_best = evaluations
            .iter()
            .min_by(|left, right| {
                left.1
                    .partial_cmp(&right.1)
                    .expect("mock fitness is always finite")
            })
            .expect("sep-CMA-ES always samples a non-empty population");
        retain_if_better_on_validation(
            &world,
            generation_best.0.parameters(),
            validation_task_count,
            validation_seed,
            &mut best_head,
            &mut best_reward,
            &mut best_validation_reward,
        );
        retain_if_better_on_validation(
            &world,
            optimizer.mean(),
            validation_task_count,
            validation_seed,
            &mut best_head,
            &mut best_reward,
            &mut best_validation_reward,
        );
        reward_history.push(best_reward);
    }

    let (learned_workers, learned_roles): (Vec<_>, Vec<_>) = world
        .domain_features
        .iter()
        .map(|feature| route(&best_head, feature))
        .unzip();
    let specialist_hits = learned_workers
        .iter()
        .enumerate()
        .filter(|(domain, worker)| *domain == **worker)
        .count();

    MockTrainingResult {
        best_head,
        best_reward,
        chance_reward: world.chance_reward,
        optimal_reward: world.optimal_reward,
        learned_workers,
        learned_roles,
        specialist_hits,
        reward_history,
        iterations_completed: options.iterations,
    }
}

/// Bias-free split linear head: `logits = W @ feature`, followed by independent
/// argmax operations over the worker and role rows.
fn route(head: &[f64], feature: &Feature) -> (usize, usize) {
    assert_eq!(
        head.len(),
        MOCK_HEAD_DIM,
        "mock router head must have {MOCK_HEAD_DIM} weights"
    );

    let mut logits = [0.0; MOCK_HEAD_ROWS];
    for (row, logit) in logits.iter_mut().enumerate() {
        *logit = head[row * MOCK_FEATURE_DIM..(row + 1) * MOCK_FEATURE_DIM]
            .iter()
            .zip(feature)
            .map(|(weight, value)| weight * value)
            .sum();
    }

    (
        argmax(&logits[..MOCK_WORKER_COUNT]),
        argmax(&logits[MOCK_WORKER_COUNT..]),
    )
}

fn argmax(values: &[f64]) -> usize {
    values.iter().enumerate().skip(1).fold(
        0,
        |best, (index, value)| {
            if value > &values[best] {
                index
            } else {
                best
            }
        },
    )
}

/// Mean terminal reward over synthetic tasks (`J(theta)` in the TRINITY paper).
fn evaluate(head: &[f64], world: &MockWorld, task_count: usize, seed: u64) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let reward = (0..task_count)
        .map(|_| {
            let (domain, feature) = world.sample_task(&mut rng);
            let (worker, _) = route(head, &feature);
            world.solve(domain, worker, &mut rng)
        })
        .sum::<f64>();
    reward / task_count as f64
}

fn rollout_seed(seed: u64, iteration: usize, repeat: usize) -> u64 {
    seed.wrapping_add((iteration as u64).wrapping_mul(1_000))
        .wrapping_add(repeat as u64)
}

fn retain_if_better_on_validation(
    world: &MockWorld,
    candidate: &[f64],
    validation_task_count: usize,
    validation_seed: u64,
    best_head: &mut Vec<f64>,
    best_reward: &mut f64,
    best_validation_reward: &mut f64,
) {
    let validation_reward = evaluate(candidate, world, validation_task_count, validation_seed);
    if validation_reward > *best_validation_reward {
        candidate.clone_into(best_head);
        *best_reward = world.expected_routing_reward(candidate);
        *best_validation_reward = validation_reward;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_geometry_and_result_dimensions_match_trinity_split_head() {
        assert_eq!(MOCK_HEAD_ROWS, 7);
        assert_eq!(MOCK_HEAD_DIM, 112);

        let result = train_mock_router(MockTrainOptions {
            iterations: 0,
            tasks_per_repeat: 1,
            repeats: 1,
            ..MockTrainOptions::default()
        });
        assert_eq!(result.best_head.len(), MOCK_HEAD_DIM);
        assert_eq!(result.learned_workers.len(), MOCK_DOMAIN_COUNT);
        assert_eq!(result.learned_roles.len(), MOCK_DOMAIN_COUNT);
        assert_eq!(result.reward_history.len(), 1);
        assert_eq!(result.iterations_completed, 0);
        assert!(result.optimal_reward > result.chance_reward + 0.3);
    }

    #[test]
    fn mock_training_is_exactly_reproducible() {
        let options = MockTrainOptions {
            iterations: 4,
            tasks_per_repeat: 16,
            repeats: 2,
            seed: 7,
            ..MockTrainOptions::default()
        };
        assert_eq!(train_mock_router(options), train_mock_router(options));
    }

    #[test]
    fn sep_cma_es_learns_useful_specialist_routing() {
        let result = train_mock_router(MockTrainOptions {
            iterations: 35,
            tasks_per_repeat: 48,
            repeats: 3,
            seed: 42,
            ..MockTrainOptions::default()
        });
        let gap_fraction = (result.best_reward - result.chance_reward)
            / (result.optimal_reward - result.chance_reward);

        assert!(
            result.specialist_hits == MOCK_DOMAIN_COUNT || gap_fraction >= 0.60,
            "mock training learned only {}/{} specialists and {:.1}% of the chance-to-optimal gap: {result:?}",
            result.specialist_hits,
            MOCK_DOMAIN_COUNT,
            gap_fraction * 100.0,
        );
    }
}
