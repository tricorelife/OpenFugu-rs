//! Real per-step rollout fitness for training the TRINITY router head.
//!
//! The optimizer itself lives in the parent [`crate::train`] module. This
//! module supplies the expensive objective used by OpenFugu's per-step
//! trainer: replace the router head with each sep-CMA-ES candidate, run the
//! complete coordinator loop for every task, and minimize the negative
//! terminal numeric-answer accuracy.

use std::fs;
use std::path::Path;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Deserializer, Serialize};

use crate::conductor::Conductor;
use crate::config::ConductorConfig;
use crate::error::{FuguError, Result};
use crate::router::TrinityRouter;
use crate::types::{AgentMask, GenerationOptions, Message};
use crate::workers::WorkerPool;

use super::{CmaOptions, SepCmaEs};

/// One supervised numeric-answer rollout task.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrainingTask {
    pub question: String,
    #[serde(deserialize_with = "deserialize_answer")]
    pub answer: String,
}

impl TrainingTask {
    pub fn new(question: impl Into<String>, answer: impl Into<String>) -> Self {
        Self {
            question: question.into(),
            answer: answer.into(),
        }
    }
}

/// Parse tasks from either one JSON array or newline-delimited JSON objects.
///
/// JSONL blank lines are ignored. Numeric JSON values in the `answer` field
/// are accepted and converted to their JSON spelling, while questions must be
/// strings.
pub fn parse_training_tasks(input: &str) -> Result<Vec<TrainingTask>> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let trimmed = input.trim_start();

    if trimmed.starts_with('[') {
        return serde_json::from_str(trimmed).map_err(FuguError::from);
    }

    let mut tasks = Vec::new();
    for (line_index, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let task = serde_json::from_str(line).map_err(|error| {
            FuguError::InvalidRequest(format!(
                "invalid training-task JSONL at line {}: {error}",
                line_index + 1
            ))
        })?;
        tasks.push(task);
    }
    Ok(tasks)
}

/// Load a JSON-array or JSONL task file from disk.
pub fn load_training_tasks(path: impl AsRef<Path>) -> Result<Vec<TrainingTask>> {
    let contents = fs::read_to_string(path)?;
    parse_training_tasks(&contents)
}

/// Return the last number using the exact ASCII behavior of OpenFugu's Python
/// reward helper:
///
/// `re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))[-1]`
///
/// The returned spelling is intentionally not normalized. In particular,
/// `"42."` remains `"42."`, matching the Python regular expression.
pub fn numeric_answer(text: &str) -> Option<String> {
    let without_commas = text.replace(',', "");
    let bytes = without_commas.as_bytes();
    let mut cursor = 0;
    let mut last = None;

    while cursor < bytes.len() {
        let start = cursor;
        let digit_start = if bytes[cursor] == b'-' {
            if cursor + 1 < bytes.len() && bytes[cursor + 1].is_ascii_digit() {
                cursor + 1
            } else {
                cursor += 1;
                continue;
            }
        } else if bytes[cursor].is_ascii_digit() {
            cursor
        } else {
            cursor += 1;
            continue;
        };

        cursor = digit_start + 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if cursor < bytes.len() && bytes[cursor] == b'.' {
            cursor += 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
        }

        last = Some(without_commas[start..cursor].to_string());
    }

    last
}

/// Controls for real per-step head training.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutTrainOptions {
    /// Number of sep-CMA-ES generations.
    pub generations: usize,
    /// Initial global sep-CMA-ES step size.
    pub sigma: f64,
    /// Seed used independently for candidate sampling and adaptive masks.
    pub seed: u64,
    /// Maximum coordinator turns per task.
    pub max_turns: usize,
    /// If set, offer exactly `k` of the router's `n` workers per task.
    pub adaptive_k: Option<usize>,
}

impl Default for RolloutTrainOptions {
    fn default() -> Self {
        Self {
            generations: 6,
            sigma: 0.3,
            seed: 42,
            max_turns: 4,
            adaptive_k: None,
        }
    }
}

impl RolloutTrainOptions {
    /// Validate options against the configured router worker count.
    pub fn validate(&self, num_workers: usize) -> Result<()> {
        if self.generations == 0 {
            return Err(FuguError::InvalidRequest(
                "rollout generations must be greater than zero".to_string(),
            ));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(FuguError::InvalidRequest(
                "rollout sigma must be finite and greater than zero".to_string(),
            ));
        }
        if self.max_turns == 0 {
            return Err(FuguError::InvalidRequest(
                "rollout max_turns must be greater than zero".to_string(),
            ));
        }
        if num_workers == 0 {
            return Err(FuguError::InvalidRequest(
                "rollout training requires at least one router worker".to_string(),
            ));
        }
        if let Some(k) = self.adaptive_k {
            if k == 0 || k > num_workers {
                return Err(FuguError::InvalidRequest(format!(
                    "adaptive_k must be between 1 and {num_workers}, got {k}"
                )));
            }
        }
        Ok(())
    }
}

/// Summary and best deployable head produced by rollout training.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutTrainingResult {
    /// Best bias-free head vector, in router row-major order.
    pub best_head: Vec<f32>,
    /// Accuracy of the unmodified starting head under the same task masks.
    pub base_accuracy: f64,
    /// Best accuracy seen across the baseline and all sampled candidates.
    pub best_accuracy: f64,
    /// CMA fitness corresponding to `best_accuracy` (always its negation).
    pub best_fitness: f64,
    /// Best candidate accuracy from each completed generation.
    pub generation_best_accuracies: Vec<f64>,
    /// Number of candidate heads evaluated, excluding the baseline.
    pub candidate_evaluations: usize,
    /// Total task rollouts, including the one baseline evaluation.
    pub task_rollouts: usize,
}

impl RolloutTrainingResult {
    pub fn best_head_vector(&self) -> &[f32] {
        &self.best_head
    }
}

/// Build one deterministic k-of-n availability mask per task.
///
/// The masks are generated once before optimization and then reused for the
/// baseline and every candidate, so fitness comparisons see the same offered
/// worker subsets.
pub fn generate_adaptive_masks(
    task_count: usize,
    num_workers: usize,
    k: usize,
    seed: u64,
) -> Result<Vec<AgentMask>> {
    if num_workers == 0 {
        return Err(FuguError::InvalidRequest(
            "adaptive masks require at least one worker".to_string(),
        ));
    }
    if k == 0 || k > num_workers {
        return Err(FuguError::InvalidRequest(format!(
            "adaptive mask k must be between 1 and {num_workers}, got {k}"
        )));
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut masks = Vec::with_capacity(task_count);
    for _ in 0..task_count {
        let mut indices: Vec<usize> = (0..num_workers).collect();
        indices.shuffle(&mut rng);
        let mut mask = vec![false; num_workers];
        for index in indices.into_iter().take(k) {
            mask[index] = true;
        }
        masks.push(mask);
    }
    Ok(masks)
}

/// Train a router head against real terminal per-step rollout accuracy.
///
/// Routing is deterministic argmax (`sample_routes=false`). Worker generation
/// is requested at temperature zero, and an adaptive mask (when configured) is
/// fixed per task for the complete training run.
pub async fn train_head_rollouts(
    base_router: &TrinityRouter,
    workers: WorkerPool,
    conductor_config: ConductorConfig,
    tasks: &[TrainingTask],
    opts: RolloutTrainOptions,
) -> Result<RolloutTrainingResult> {
    opts.validate(base_router.num_workers())?;
    validate_tasks(tasks)?;

    let pool_ids = workers.list_workers();
    if base_router.worker_ids() != pool_ids.as_slice() {
        return Err(FuguError::InvalidRequest(format!(
            "router worker IDs {:?} do not match worker-pool IDs {:?}",
            base_router.worker_ids(),
            pool_ids
        )));
    }

    let masks = match opts.adaptive_k {
        Some(k) => Some(generate_adaptive_masks(
            tasks.len(),
            base_router.num_workers(),
            k,
            opts.seed,
        )?),
        None => None,
    };

    let base_head = base_router.head_vector();
    if base_head.is_empty() {
        return Err(FuguError::InvalidRequest(
            "router head must contain at least one trainable weight".to_string(),
        ));
    }

    let base_accuracy = evaluate_head(
        base_router,
        &base_head,
        &workers,
        &conductor_config,
        tasks,
        masks.as_deref(),
        opts.max_turns,
    )
    .await?;

    let mut optimizer = SepCmaEs::new(
        base_head.iter().map(|&value| f64::from(value)).collect(),
        opts.sigma,
        CmaOptions {
            seed: opts.seed,
            ..CmaOptions::default()
        },
    );
    let mut best_head = base_head;
    let mut best_accuracy = base_accuracy;
    let mut generation_best_accuracies = Vec::with_capacity(opts.generations);
    let mut candidate_evaluations = 0usize;

    for generation in 0..opts.generations {
        let candidates = optimizer.ask()?;
        candidate_evaluations += candidates.len();
        let mut evaluations = Vec::with_capacity(candidates.len());

        for candidate in candidates {
            let candidate_head = head_to_f32(candidate.parameters())?;
            let accuracy = evaluate_head(
                base_router,
                &candidate_head,
                &workers,
                &conductor_config,
                tasks,
                masks.as_deref(),
                opts.max_turns,
            )
            .await
            .map_err(|error| {
                FuguError::Conductor(format!(
                    "rollout evaluation failed for generation {generation}, candidate {}: {error}",
                    candidate.index
                ))
            })?;

            if accuracy > best_accuracy {
                best_accuracy = accuracy;
                best_head = candidate_head;
            }
            evaluations.push((candidate, -accuracy));
        }

        let (_, generation_best_fitness) = optimizer.tell(&evaluations)?;
        generation_best_accuracies.push(-generation_best_fitness);
    }

    Ok(RolloutTrainingResult {
        best_head,
        base_accuracy,
        best_accuracy,
        best_fitness: -best_accuracy,
        generation_best_accuracies,
        candidate_evaluations,
        task_rollouts: (candidate_evaluations + 1) * tasks.len(),
    })
}

async fn evaluate_head(
    base_router: &TrinityRouter,
    head: &[f32],
    workers: &WorkerPool,
    conductor_config: &ConductorConfig,
    tasks: &[TrainingTask],
    masks: Option<&[AgentMask]>,
    max_turns: usize,
) -> Result<f64> {
    let router = base_router.clone_with_head_vector(head)?;
    let conductor = Conductor::new(router, workers.clone(), conductor_config.clone());
    let generation = GenerationOptions {
        temperature: Some(0.0),
        ..GenerationOptions::default()
    };
    let mut solved = 0usize;

    for (task_index, task) in tasks.iter().enumerate() {
        let messages = [Message::user(&task.question)];
        let mask = masks.map(|all| &all[task_index]);
        let run = conductor
            .coordinate_perstep_with_options(&messages, Some(max_turns), mask, &generation, false)
            .await?;

        let actual = numeric_answer(&run.final_text);
        let expected = numeric_answer(&task.answer);
        if actual.is_some() && actual == expected {
            solved += 1;
        }
    }

    Ok(solved as f64 / tasks.len() as f64)
}

fn validate_tasks(tasks: &[TrainingTask]) -> Result<()> {
    if tasks.is_empty() {
        return Err(FuguError::InvalidRequest(
            "rollout training requires at least one task".to_string(),
        ));
    }
    for (index, task) in tasks.iter().enumerate() {
        if task.question.trim().is_empty() {
            return Err(FuguError::InvalidRequest(format!(
                "training task {index} has an empty question"
            )));
        }
        if numeric_answer(&task.answer).is_none() {
            return Err(FuguError::InvalidRequest(format!(
                "training task {index} answer contains no numeric value"
            )));
        }
    }
    Ok(())
}

fn head_to_f32(values: &[f64]) -> Result<Vec<f32>> {
    values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let converted = value as f32;
            if converted.is_finite() {
                Ok(converted)
            } else {
                Err(FuguError::InvalidRequest(format!(
                    "CMA candidate head value {index} cannot be represented as finite f32"
                )))
            }
        })
        .collect()
}

fn deserialize_answer<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    match value {
        serde_json::Value::String(value) => Ok(value),
        serde_json::Value::Number(value) => Ok(value.to_string()),
        other => Err(serde::de::Error::custom(format!(
            "answer must be a string or number, got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_array_and_jsonl() {
        let array = r#####"[
            {"question":"one plus one?","answer":"#### 2"},
            {"question":"half of five?","answer":2.5}
        ]"#####;
        assert_eq!(
            parse_training_tasks(array).unwrap(),
            vec![
                TrainingTask::new("one plus one?", "#### 2"),
                TrainingTask::new("half of five?", "2.5"),
            ]
        );

        let jsonl = concat!(
            "\u{feff}{\"question\":\"q1\",\"answer\":\"1,234\"}\n",
            "\n",
            "{\"question\":\"q2\",\"answer\":-7.5}\n"
        );
        assert_eq!(
            parse_training_tasks(jsonl).unwrap(),
            vec![
                TrainingTask::new("q1", "1,234"),
                TrainingTask::new("q2", "-7.5"),
            ]
        );
    }

    #[test]
    fn jsonl_error_reports_line_number() {
        let error =
            parse_training_tasks("{\"question\":\"ok\",\"answer\":1}\n\n{not-json}\n").unwrap_err();
        assert!(error.to_string().contains("line 3"), "{error}");
    }

    #[test]
    fn numeric_answer_matches_python_helper_semantics() {
        assert_eq!(
            numeric_answer("first 1,234 then -56.75"),
            Some("-56.75".into())
        );
        assert_eq!(numeric_answer("answer: 42."), Some("42.".into()));
        assert_eq!(numeric_answer("1.2.3"), Some("3".into()));
        assert_eq!(numeric_answer("scientific 1e3"), Some("3".into()));
        assert_eq!(numeric_answer("leading .5"), Some("5".into()));
        assert_eq!(numeric_answer("no number"), None);
    }

    #[test]
    fn adaptive_masks_are_fixed_reproducible_k_of_n() {
        let first = generate_adaptive_masks(12, 7, 3, 99).unwrap();
        let second = generate_adaptive_masks(12, 7, 3, 99).unwrap();
        let different = generate_adaptive_masks(12, 7, 3, 100).unwrap();

        assert_eq!(first, second);
        assert_ne!(first, different);
        assert!(first.iter().all(|mask| mask.len() == 7));
        assert!(first
            .iter()
            .all(|mask| mask.iter().filter(|&&enabled| enabled).count() == 3));
    }

    #[test]
    fn validates_options_and_tasks_without_running_models() {
        let valid = RolloutTrainOptions::default();
        valid.validate(7).unwrap();

        for invalid in [
            RolloutTrainOptions {
                generations: 0,
                ..valid.clone()
            },
            RolloutTrainOptions {
                sigma: 0.0,
                ..valid.clone()
            },
            RolloutTrainOptions {
                sigma: f64::NAN,
                ..valid.clone()
            },
            RolloutTrainOptions {
                max_turns: 0,
                ..valid.clone()
            },
            RolloutTrainOptions {
                adaptive_k: Some(8),
                ..valid.clone()
            },
            RolloutTrainOptions {
                adaptive_k: Some(0),
                ..valid.clone()
            },
        ] {
            assert!(invalid.validate(7).is_err());
        }
        assert!(valid.validate(0).is_err());

        assert!(validate_tasks(&[]).is_err());
        assert!(validate_tasks(&[TrainingTask::new("", "1")]).is_err());
        assert!(validate_tasks(&[TrainingTask::new("question", "none")]).is_err());
        validate_tasks(&[TrainingTask::new("question", "work #### 1,234")]).unwrap();
    }

    #[test]
    fn adaptive_mask_parameter_validation_is_offline() {
        assert!(generate_adaptive_masks(1, 0, 1, 1).is_err());
        assert!(generate_adaptive_masks(1, 3, 0, 1).is_err());
        assert!(generate_adaptive_masks(1, 3, 4, 1).is_err());
        assert_eq!(
            generate_adaptive_masks(2, 3, 3, 1).unwrap(),
            vec![vec![true; 3], vec![true; 3]]
        );
    }
}
