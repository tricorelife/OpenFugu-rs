//! Per-step training — separable CMA-ES optimizer for the router head.
//!
//! Upstream OpenFugu trains the TRINITY router head with **sep-CMA-ES**, where a
//! candidate head vector's fitness is the terminal reward of a full multi-round
//! per-step Coordinator rollout.
//!
//! This module implements the **optimizer** faithfully and generically: a
//! separable (diagonal-covariance) CMA-ES that minimizes an arbitrary fitness
//! closure `FnMut(&[f64]) -> f64`. It is dependency-light and fully tested on
//! synthetic objectives.
//!
//! ## Scope boundary
//!
//! The optimizer is real and converges. Wiring the *actual* fitness — a
//! per-step [`coordinate_perstep`](crate::conductor::Conductor::coordinate_perstep)
//! rollout scored by a reward model — requires a real inference backend (GPU),
//! which the current mock-inference build does not provide. Plug your rollout
//! reward into the `fitness` closure to train against real trajectories:
//!
//! ```no_run
//! use fugufork::train::{SepCmaEs, CmaOptions};
//! // dim = num_workers * num_roles * hidden_dim (the head weight count)
//! let mut es = SepCmaEs::new(vec![0.0; 48], 0.3, CmaOptions::default());
//! let (best, score) = es.optimize(|head| {
//!     // TODO: overlay `head` onto the router, run a rollout, return -reward
//!     head.iter().map(|x| x * x).sum::<f64>()
//! }, 50);
//! let _ = (best, score);
//! ```
//!
//! Expensive rollouts can instead be evaluated concurrently through the
//! ask/tell interface.  [`SepCmaEs::ask`] samples one complete generation and
//! [`SepCmaEs::tell`] accepts the finished evaluations in any order.

use crate::error::{FuguError, Result};
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::{Rng, SeedableRng};
use ndarray_rand::rand_distr::StandardNormal;
use tracing::debug;

/// Tunable CMA-ES hyper-parameters. Defaults follow Hansen's standard settings.
#[derive(Debug, Clone)]
pub struct CmaOptions {
    /// Population size λ. `None` → `4 + floor(3 ln n)`.
    pub lambda: Option<usize>,
    /// RNG seed for reproducibility.
    pub seed: u64,
    /// Stop early once the best fitness is ≤ this value.
    pub target_fitness: Option<f64>,
}

impl Default for CmaOptions {
    fn default() -> Self {
        Self {
            lambda: None,
            seed: 42,
            target_fitness: None,
        }
    }
}

/// One member of a population sampled by [`SepCmaEs::ask`].
///
/// `generation` and `index` make it safe to collect evaluations from
/// concurrent tasks in completion order.  [`SepCmaEs::tell`] validates all
/// three fields against the outstanding generation before updating the
/// optimizer.  Callers should therefore treat candidates as immutable.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Zero-based generation that produced this candidate.
    pub generation: usize,
    /// Stable position within that generation's population.
    pub index: usize,
    /// Router-head parameter vector to evaluate.
    pub parameters: Vec<f64>,
}

impl Candidate {
    /// Parameter vector to pass to an external fitness evaluator.
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }
}

#[derive(Debug, Clone)]
struct PendingGeneration {
    generation: usize,
    candidates: Vec<Candidate>,
}

/// Separable (diagonal-covariance) CMA-ES minimizer.
///
/// Tracks the distribution mean, a global step size `σ`, and a per-dimension
/// variance vector (the diagonal of the covariance matrix).
pub struct SepCmaEs {
    dim: usize,
    mean: Vec<f64>,
    sigma: f64,

    // Diagonal covariance and its square root (per-dimension std multipliers).
    c_diag: Vec<f64>,
    d_diag: Vec<f64>,

    // Evolution paths.
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,

    // Selection.
    lambda: usize,
    mu: usize,
    weights: Vec<f64>,
    mu_eff: f64,

    // Adaptation constants.
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    chi_n: f64,

    target_fitness: Option<f64>,
    gen: usize,
    rng: StdRng,
    pending: Option<PendingGeneration>,
}

impl SepCmaEs {
    /// Create an optimizer starting from `initial_mean` with step size `sigma`.
    pub fn new(initial_mean: Vec<f64>, sigma: f64, opts: CmaOptions) -> Self {
        let n = initial_mean.len();
        assert!(n > 0, "dimension must be > 0");
        assert!(sigma > 0.0, "sigma must be > 0");

        let nf = n as f64;
        let lambda = opts
            .lambda
            .unwrap_or_else(|| 4 + (3.0 * nf.ln()).floor() as usize)
            .max(2);
        let mu = lambda / 2;

        // Log-decreasing recombination weights, normalized to sum to 1.
        let mut weights: Vec<f64> = (0..mu)
            .map(|i| (mu as f64 + 0.5).ln() - ((i + 1) as f64).ln())
            .collect();
        let w_sum: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= w_sum;
        }
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

        // Standard adaptation constants (Hansen CMA-ES tutorial).
        let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * ((mu_eff - 1.0) / (nf + 1.0)).sqrt().max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf);
        let c_1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let c_mu = ((1.0 - c_1)
            .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff)))
        .max(0.0);
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

        Self {
            dim: n,
            mean: initial_mean,
            sigma,
            c_diag: vec![1.0; n],
            d_diag: vec![1.0; n],
            p_sigma: vec![0.0; n],
            p_c: vec![0.0; n],
            lambda,
            mu,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            target_fitness: opts.target_fitness,
            gen: 0,
            rng: StdRng::seed_from_u64(opts.seed),
            pending: None,
        }
    }

    /// Current distribution mean (the incumbent solution).
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Current global step size.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Population size λ.
    pub fn lambda(&self) -> usize {
        self.lambda
    }

    /// Number of parents μ used for recombination.
    pub fn mu(&self) -> usize {
        self.mu
    }

    /// Sample one complete generation for external evaluation.
    ///
    /// Only one generation may be outstanding at a time.  This keeps late or
    /// duplicated asynchronous results from being applied to the wrong
    /// distribution.  The returned candidates may be evaluated concurrently
    /// and passed to [`tell`](Self::tell) in any order.
    pub fn ask(&mut self) -> Result<Vec<Candidate>> {
        if let Some(pending) = &self.pending {
            return Err(FuguError::InvalidRequest(format!(
                "sep-CMA-ES generation {} is still awaiting tell",
                pending.generation
            )));
        }

        let mut candidates = Vec::with_capacity(self.lambda);
        for index in 0..self.lambda {
            let z: Vec<f64> = (0..self.dim)
                .map(|_| self.rng.sample(StandardNormal))
                .collect();
            let parameters: Vec<f64> = (0..self.dim)
                .map(|j| self.mean[j] + self.sigma * self.d_diag[j] * z[j])
                .collect();

            if parameters.iter().any(|value| !value.is_finite()) {
                return Err(FuguError::Internal(
                    "sep-CMA-ES sampled a non-finite candidate; check the initial mean and sigma"
                        .to_string(),
                ));
            }

            candidates.push(Candidate {
                generation: self.gen,
                index,
                parameters,
            });
        }

        self.pending = Some(PendingGeneration {
            generation: self.gen,
            candidates: candidates.clone(),
        });
        Ok(candidates)
    }

    /// Update the distribution from one externally evaluated generation.
    ///
    /// Each tuple contains a candidate returned by the most recent
    /// [`ask`](Self::ask) and its scalar fitness (lower is better). Results may
    /// arrive in any order. Quantity, generation, index, parameter dimension,
    /// candidate identity, and fitness finiteness are validated before any
    /// optimizer state is changed. A validation error leaves the pending
    /// generation intact so the caller can correct and retry it.
    pub fn tell(&mut self, evaluations: &[(Candidate, f64)]) -> Result<(Vec<f64>, f64)> {
        let pending = self.pending.as_ref().ok_or_else(|| {
            FuguError::InvalidRequest(
                "sep-CMA-ES tell called without an outstanding ask".to_string(),
            )
        })?;

        if evaluations.len() != self.lambda {
            return Err(FuguError::InvalidRequest(format!(
                "sep-CMA-ES tell expected {} evaluations, got {}",
                self.lambda,
                evaluations.len()
            )));
        }

        let mut seen = vec![false; self.lambda];
        // Store by candidate index so equal-fitness tie-breaking is identical
        // regardless of the order in which asynchronous tasks completed.
        let mut population: Vec<Option<(Vec<f64>, f64)>> = vec![None; self.lambda];
        for (candidate, fitness) in evaluations {
            if candidate.parameters.len() != self.dim {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate {} has dimension {}, expected {}",
                    candidate.index,
                    candidate.parameters.len(),
                    self.dim
                )));
            }
            if candidate.parameters.iter().any(|value| !value.is_finite()) {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate {} contains a non-finite parameter",
                    candidate.index
                )));
            }
            if !fitness.is_finite() {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate {} has non-finite fitness {fitness}",
                    candidate.index
                )));
            }
            if candidate.generation != pending.generation {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate {} belongs to generation {}, expected {}",
                    candidate.index, candidate.generation, pending.generation
                )));
            }
            if candidate.index >= self.lambda {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate index {} is outside population size {}",
                    candidate.index, self.lambda
                )));
            }
            if seen[candidate.index] {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate index {} was evaluated more than once",
                    candidate.index
                )));
            }

            let expected = &pending.candidates[candidate.index];
            let parameters_match = candidate
                .parameters
                .iter()
                .zip(&expected.parameters)
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits());
            if !parameters_match {
                return Err(FuguError::InvalidRequest(format!(
                    "sep-CMA-ES candidate {} parameters do not match the outstanding generation",
                    candidate.index
                )));
            }

            seen[candidate.index] = true;
            population[candidate.index] = Some((expected.parameters.clone(), *fitness));
        }

        let population = population
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                item.ok_or_else(|| {
                    FuguError::Internal(format!(
                        "sep-CMA-ES validated batch is missing candidate {index}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // All validation completed successfully.  Consume the outstanding
        // batch only now, so invalid asynchronous responses are retryable.
        self.pending = None;
        Ok(self.update_distribution(population))
    }

    /// Fallible synchronous single-generation evaluation.
    ///
    /// This is the synchronous counterpart of [`ask`](Self::ask) plus
    /// [`tell`](Self::tell), and is useful when a fitness function can fail by
    /// returning a non-finite score.
    pub fn try_step<F>(&mut self, mut fitness: F) -> Result<(Vec<f64>, f64)>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let candidates = self.ask()?;
        let evaluations: Vec<(Candidate, f64)> = candidates
            .into_iter()
            .map(|candidate| {
                let score = fitness(candidate.parameters());
                (candidate, score)
            })
            .collect();
        let result = self.tell(&evaluations);
        if result.is_err() {
            // `try_step` owns its sampled batch, so there is no external
            // caller that could repair it after an invalid fitness result.
            self.pending = None;
        }
        result
    }

    /// Run a single generation against `fitness` (lower is better) and return
    /// the best `(candidate, fitness)` sampled this generation.
    ///
    /// This compatibility wrapper preserves the original infallible API. New
    /// code that receives untrusted fitness values should use
    /// [`try_step`](Self::try_step).
    pub fn step<F>(&mut self, fitness: F) -> (Vec<f64>, f64)
    where
        F: FnMut(&[f64]) -> f64,
    {
        self.try_step(fitness)
            .expect("sep-CMA-ES step received invalid optimizer state or fitness")
    }

    // Index loops read several parallel per-dimension arrays (mean, d_diag,
    // p_c, c_diag) in lock-step; explicit indices are clearer than nested zips.
    #[allow(clippy::needless_range_loop)]
    fn update_distribution(&mut self, mut pop: Vec<(Vec<f64>, f64)>) -> (Vec<f64>, f64) {
        let n = self.dim;

        // Sort ascending by fitness (minimization). Fitness was checked by
        // `tell`, so partial_cmp cannot fail here.
        pop.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .expect("validated finite CMA-ES fitness")
        });
        let best = (pop[0].0.clone(), pop[0].1);

        let mean_old = self.mean.clone();

        // Recombine mean from the μ best.
        let mut mean_new = vec![0.0; n];
        for (i, w) in self.weights.iter().enumerate() {
            for j in 0..n {
                mean_new[j] += w * pop[i].0[j];
            }
        }

        // Update p_sigma (uses C^{-1/2} = diag(1/d)).
        let cs_factor = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for j in 0..n {
            let step = (mean_new[j] - mean_old[j]) / (self.sigma * self.d_diag[j]);
            self.p_sigma[j] = (1.0 - self.c_sigma) * self.p_sigma[j] + cs_factor * step;
        }
        let ps_norm = l2(&self.p_sigma);

        // hsig gate.
        let hsig = (ps_norm / (1.0 - (1.0 - self.c_sigma).powi(2 * (self.gen as i32 + 1))).sqrt())
            < (1.4 + 2.0 / (n as f64 + 1.0)) * self.chi_n;
        let hsig_f = if hsig { 1.0 } else { 0.0 };

        // Update p_c.
        let cc_factor = (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for j in 0..n {
            let step = (mean_new[j] - mean_old[j]) / self.sigma;
            self.p_c[j] = (1.0 - self.c_c) * self.p_c[j] + hsig_f * cc_factor * step;
        }

        // Update the diagonal covariance.
        let one_minus_hsig = (1.0 - hsig_f) * self.c_c * (2.0 - self.c_c);
        for j in 0..n {
            let mut rank_mu = 0.0;
            for (i, w) in self.weights.iter().enumerate() {
                let y = (pop[i].0[j] - mean_old[j]) / self.sigma;
                rank_mu += w * y * y;
            }
            let rank_one = self.p_c[j] * self.p_c[j] + one_minus_hsig * self.c_diag[j];
            self.c_diag[j] = (1.0 - self.c_1 - self.c_mu) * self.c_diag[j]
                + self.c_1 * rank_one
                + self.c_mu * rank_mu;
            // Guard against numerical drift below zero.
            if self.c_diag[j] < 1e-20 {
                self.c_diag[j] = 1e-20;
            }
            self.d_diag[j] = self.c_diag[j].sqrt();
        }

        // Step-size control.
        self.sigma *= ((self.c_sigma / self.d_sigma) * (ps_norm / self.chi_n - 1.0)).exp();
        if !self.sigma.is_finite() || self.sigma < 1e-20 {
            self.sigma = 1e-20;
        }

        self.mean = mean_new;
        self.gen += 1;

        debug!(
            gen = self.gen,
            sigma = self.sigma,
            best_fitness = best.1,
            "sep-CMA-ES generation"
        );

        best
    }

    /// Run up to `max_gens` generations, returning the best `(candidate,
    /// fitness)` seen across the whole run. Stops early on `target_fitness`.
    pub fn optimize<F>(&mut self, mut fitness: F, max_gens: usize) -> (Vec<f64>, f64)
    where
        F: FnMut(&[f64]) -> f64,
    {
        let mut best_x = self.mean.clone();
        let mut best_f = fitness(&best_x);

        for _ in 0..max_gens {
            let (x, f) = self.step(&mut fitness);
            if f < best_f {
                best_f = f;
                best_x = x;
            }
            if let Some(t) = self.target_fitness {
                if best_f <= t {
                    break;
                }
            }
        }
        (best_x, best_f)
    }
}

/// Euclidean norm.
fn l2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constants_are_finite_and_sane() {
        let es = SepCmaEs::new(vec![0.0; 10], 0.5, CmaOptions::default());
        assert!(es.lambda() >= 2);
        assert!(es.mu >= 1 && es.mu <= es.lambda);
        assert!(es.mu_eff > 0.0 && es.mu_eff.is_finite());
        assert!(es.c_sigma > 0.0 && es.c_sigma < 1.0);
        assert!(es.c_c > 0.0 && es.c_c <= 1.0);
        assert!(es.c_1 >= 0.0 && es.c_mu >= 0.0);
        assert!(es.c_1 + es.c_mu <= 1.0 + 1e-9);
        // Weights are normalized.
        let wsum: f64 = es.weights.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_minimizes_sphere() {
        // f(x) = sum x_i^2, optimum 0 at origin. Start off-origin.
        let mut es = SepCmaEs::new(vec![3.0; 5], 1.0, CmaOptions::default());
        let (_best, f) = es.optimize(|x| x.iter().map(|v| v * v).sum::<f64>(), 200);
        assert!(f < 1e-6, "sphere not minimized: best fitness = {f}");
    }

    #[test]
    fn test_minimizes_shifted_sphere() {
        // Optimum at x = [1, -2, 3, 0.5].
        let target = [1.0, -2.0, 3.0, 0.5];
        let mut es = SepCmaEs::new(
            vec![0.0; 4],
            1.0,
            CmaOptions {
                seed: 7,
                ..Default::default()
            },
        );
        let (best, f) = es.optimize(
            |x| {
                x.iter()
                    .zip(target.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
            },
            300,
        );
        assert!(f < 1e-5, "shifted sphere fitness too high: {f}");
        for (a, b) in best.iter().zip(target.iter()) {
            assert!((a - b).abs() < 1e-2, "coord off: {a} vs {b}");
        }
    }

    #[test]
    fn test_minimizes_separable_ellipsoid() {
        // Separable ill-conditioned quadratic: sum 10^(6 i/(n-1)) x_i^2.
        let n = 5;
        let coeffs: Vec<f64> = (0..n)
            .map(|i| 10f64.powf(6.0 * i as f64 / (n as f64 - 1.0)))
            .collect();
        let mut es = SepCmaEs::new(
            vec![1.0; n],
            1.0,
            CmaOptions {
                seed: 3,
                ..Default::default()
            },
        );
        let c = coeffs.clone();
        let (_b, f) = es.optimize(
            move |x| x.iter().zip(c.iter()).map(|(v, k)| k * v * v).sum::<f64>(),
            600,
        );
        assert!(
            f < 1.0,
            "separable ellipsoid not sufficiently minimized: {f}"
        );
    }

    #[test]
    fn test_reproducible_with_seed() {
        let run = || {
            let mut es = SepCmaEs::new(
                vec![2.0; 3],
                0.8,
                CmaOptions {
                    seed: 123,
                    ..Default::default()
                },
            );
            es.optimize(|x| x.iter().map(|v| v * v).sum::<f64>(), 40).1
        };
        assert_eq!(run().to_bits(), run().to_bits());
    }

    #[test]
    fn test_ask_tell_matches_step_with_out_of_order_results() {
        let options = CmaOptions {
            lambda: Some(8),
            seed: 91,
            target_fitness: None,
        };
        let mut synchronous = SepCmaEs::new(vec![1.5, -2.0, 0.25], 0.7, options.clone());
        let mut external = SepCmaEs::new(vec![1.5, -2.0, 0.25], 0.7, options);

        let expected = synchronous.step(|x| x.iter().map(|value| value * value).sum());

        let candidates = external.ask().expect("ask should succeed");
        assert_eq!(candidates.len(), external.lambda());
        for (index, candidate) in candidates.iter().enumerate() {
            assert_eq!(candidate.generation, 0);
            assert_eq!(candidate.index, index);
            assert_eq!(candidate.parameters().len(), 3);
        }

        // Reverse completion order to model concurrent tasks finishing in an
        // arbitrary order. Candidate indices preserve the batch identity.
        let mut evaluations: Vec<_> = candidates
            .into_iter()
            .map(|candidate| {
                let fitness = candidate
                    .parameters()
                    .iter()
                    .map(|value| value * value)
                    .sum();
                (candidate, fitness)
            })
            .collect();
        evaluations.reverse();
        let actual = external.tell(&evaluations).expect("tell should succeed");

        assert_eq!(actual.1.to_bits(), expected.1.to_bits());
        assert_eq!(
            actual.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            external
                .mean()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            synchronous
                .mean()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(external.sigma().to_bits(), synchronous.sigma().to_bits());
    }

    #[test]
    fn test_ask_tell_minimizes_sphere() {
        let mut es = SepCmaEs::new(
            vec![3.0; 5],
            1.0,
            CmaOptions {
                seed: 17,
                ..Default::default()
            },
        );
        let mut best = f64::INFINITY;

        for _ in 0..200 {
            let candidates = es.ask().expect("ask should succeed");
            let mut evaluations: Vec<_> = candidates
                .into_iter()
                .map(|candidate| {
                    let fitness = candidate
                        .parameters()
                        .iter()
                        .map(|value| value * value)
                        .sum();
                    (candidate, fitness)
                })
                .collect();
            evaluations.reverse();
            let (_, generation_best) = es.tell(&evaluations).expect("tell should succeed");
            best = best.min(generation_best);
        }

        assert!(best < 1e-6, "ask/tell sphere fitness too high: {best}");
    }

    #[test]
    fn test_ask_tell_ties_are_independent_of_completion_order() {
        let options = CmaOptions {
            lambda: Some(8),
            seed: 55,
            target_fitness: None,
        };
        let mut ordered = SepCmaEs::new(vec![1.0; 3], 0.4, options.clone());
        let mut reversed = SepCmaEs::new(vec![1.0; 3], 0.4, options);

        let ordered_candidates = ordered.ask().expect("ordered ask");
        let reversed_candidates = reversed.ask().expect("reversed ask");
        let ordered_evaluations: Vec<_> = ordered_candidates
            .into_iter()
            .map(|candidate| (candidate, 1.0))
            .collect();
        let mut reversed_evaluations: Vec<_> = reversed_candidates
            .into_iter()
            .map(|candidate| (candidate, 1.0))
            .collect();
        reversed_evaluations.reverse();

        ordered.tell(&ordered_evaluations).expect("ordered tell");
        reversed.tell(&reversed_evaluations).expect("reversed tell");

        assert_eq!(
            ordered
                .mean()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            reversed
                .mean()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(ordered.sigma().to_bits(), reversed.sigma().to_bits());
    }

    #[test]
    fn test_tell_strictly_validates_batch_and_is_retryable() {
        let mut es = SepCmaEs::new(
            vec![1.0; 3],
            0.5,
            CmaOptions {
                lambda: Some(6),
                ..Default::default()
            },
        );
        let candidates = es.ask().expect("ask should succeed");

        let second_ask = es.ask().expect_err("a second ask must be rejected");
        assert!(second_ask.to_string().contains("awaiting tell"));

        let valid: Vec<_> = candidates
            .iter()
            .cloned()
            .map(|candidate| {
                let fitness = candidate
                    .parameters()
                    .iter()
                    .map(|value| value * value)
                    .sum();
                (candidate, fitness)
            })
            .collect();

        let wrong_count = es
            .tell(&valid[..valid.len() - 1])
            .expect_err("missing evaluation must be rejected");
        assert!(wrong_count.to_string().contains("expected 6 evaluations"));

        let mut wrong_dimension = valid.clone();
        wrong_dimension[0].0.parameters.pop();
        let error = es
            .tell(&wrong_dimension)
            .expect_err("wrong candidate dimension must be rejected");
        assert!(error.to_string().contains("dimension 2, expected 3"));

        let mut non_finite = valid.clone();
        non_finite[1].1 = f64::NAN;
        let error = es
            .tell(&non_finite)
            .expect_err("non-finite fitness must be rejected");
        assert!(error.to_string().contains("non-finite fitness"));

        let mut duplicate = valid.clone();
        duplicate[5].0 = duplicate[0].0.clone();
        let error = es
            .tell(&duplicate)
            .expect_err("duplicate candidate must be rejected");
        assert!(error.to_string().contains("more than once"));

        let mut modified = valid.clone();
        modified[2].0.parameters[0] += 1.0;
        let error = es
            .tell(&modified)
            .expect_err("modified candidate must be rejected");
        assert!(error.to_string().contains("do not match"));

        // Failed validation did not consume the generation: the original,
        // complete evaluation batch remains valid.
        es.tell(&valid).expect("corrected tell should succeed");
        let error = es
            .tell(&valid)
            .expect_err("the same generation cannot be applied twice");
        assert!(error.to_string().contains("without an outstanding ask"));
    }

    #[test]
    fn test_try_step_rejects_non_finite_fitness_and_recovers() {
        let mut es = SepCmaEs::new(vec![1.0; 2], 0.5, CmaOptions::default());
        let error = es
            .try_step(|_| f64::INFINITY)
            .expect_err("infinite fitness must be rejected");
        assert!(error.to_string().contains("non-finite fitness"));

        // try_step owns and clears its failed pending batch, so the optimizer
        // is not left permanently stuck after an evaluator error.
        let candidates = es.ask().expect("ask should recover after failed try_step");
        let evaluations: Vec<_> = candidates
            .into_iter()
            .map(|candidate| {
                let fitness = candidate
                    .parameters()
                    .iter()
                    .map(|value| value * value)
                    .sum();
                (candidate, fitness)
            })
            .collect();
        es.tell(&evaluations)
            .expect("finite retry should update optimizer");
    }
}
