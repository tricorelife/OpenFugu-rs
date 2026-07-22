//! Reusable real-router parity verification.
//!
//! This module contains the library counterpart of the `verify` CLI command:
//! it resolves a real artifact set, parses the published routing fixture, and
//! evaluates deterministic router decisions.  A parity miss is data, not an
//! execution error; callers receive a [`VerifyReport`] and decide how to turn
//! its [`VerifyReport::passed`] flag into process status.

use crate::config::RouterConfig;
use crate::router::TrinityRouter;
use crate::types::{AgentRole, Message};
use crate::{FuguError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Default fixture name beneath an artifact root.
pub const DEFAULT_FIXTURE_NAME: &str = "qwen_router_prompt_eval_cases.json";

/// Minimum worker-slot accuracy used by the existing parity gate.
pub const MIN_AGENT_ACCURACY: f64 = 0.90;

/// Minimum role accuracy used by the existing parity gate.
pub const MIN_ROLE_ACCURACY: f64 = 0.95;

/// Inputs for a real-router verification run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Root containing `qwen3-0.6b/`, `router_head.safetensors`, and the
    /// optional `checkpoints/` adaptation directory.
    pub artifacts_root: PathBuf,
    /// Explicit fixture path.  When omitted, the fixture is resolved beneath
    /// [`Self::artifacts_root`] using [`DEFAULT_FIXTURE_NAME`].
    pub fixture: Option<PathBuf>,
    /// Evaluate base Qwen3 without the published adapted matrices.
    pub no_svf: bool,
}

impl VerifyOptions {
    /// Construct options for the adapted-router verification path.
    pub fn new(artifacts_root: impl Into<PathBuf>) -> Self {
        Self {
            artifacts_root: artifacts_root.into(),
            fixture: None,
            no_svf: false,
        }
    }

    /// Resolve the explicitly supplied fixture or the artifact-root default.
    pub fn fixture_path(&self) -> PathBuf {
        self.fixture
            .clone()
            .unwrap_or_else(|| self.artifacts_root.join(DEFAULT_FIXTURE_NAME))
    }

    /// Build the strict local-Candle configuration used by parity checks.
    ///
    /// `require_real` deliberately disables every mock or remote fallback.
    /// Disabling SVF still requires the real backbone and published head, but
    /// omits the adaptation directory from the runtime contract.
    pub fn router_config(&self) -> RouterConfig {
        RouterConfig {
            require_real: true,
            model_dir: Some(self.artifacts_root.join("qwen3-0.6b")),
            head_path: Some(self.artifacts_root.join("router_head.safetensors")),
            adapted_weights_path: (!self.no_svf).then(|| self.artifacts_root.join("checkpoints")),
            apply_svf: !self.no_svf,
            max_sequence_length: 2048,
            ..RouterConfig::default()
        }
    }
}

/// Expected worker slot and role for one fixture case.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpectedRoute {
    pub agent_id: usize,
    pub role_id: usize,
}

/// One routing fixture case.
///
/// Extra fixture metadata such as `tags` and `notes` is intentionally ignored
/// during deserialization because it does not affect routing parity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyCase {
    #[serde(default)]
    pub id: Option<String>,
    pub messages: Vec<Message>,
    pub expected: ExpectedRoute,
}

/// Parsed routing fixture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyFixture {
    #[serde(default)]
    pub schema_version: Option<u64>,
    pub cases: Vec<VerifyCase>,
}

/// Worker and role accuracies for a verification run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct VerifyAccuracies {
    pub agent: f64,
    pub role: f64,
}

/// Details for a case where either the worker slot or role did not match.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerifyMiss {
    pub case_index: usize,
    pub case_id: Option<String>,
    pub expected_agent: usize,
    pub actual_agent: usize,
    pub expected_role: usize,
    pub actual_role: usize,
}

impl VerifyMiss {
    /// Whether this miss still selected the expected worker slot.
    pub fn agent_matches(&self) -> bool {
        self.expected_agent == self.actual_agent
    }

    /// Whether this miss still selected the expected role.
    pub fn role_matches(&self) -> bool {
        self.expected_role == self.actual_role
    }
}

/// Complete parity report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyReport {
    pub cases: usize,
    pub agent_hits: usize,
    pub role_hits: usize,
    pub accuracies: VerifyAccuracies,
    /// `true` when both published parity thresholds are met.
    ///
    /// The verifier always returns the report for a completed run, including
    /// when this value is `false`.
    pub passed: bool,
    pub misses: Vec<VerifyMiss>,
}

impl VerifyReport {
    /// Build a report from already accumulated counts and miss details.
    ///
    /// This constructor is public so callers and lightweight tests can apply
    /// exactly the same threshold calculation without loading model artifacts.
    pub fn from_counts(
        cases: usize,
        agent_hits: usize,
        role_hits: usize,
        misses: Vec<VerifyMiss>,
    ) -> Self {
        let accuracies = if cases == 0 {
            VerifyAccuracies {
                agent: 0.0,
                role: 0.0,
            }
        } else {
            VerifyAccuracies {
                agent: agent_hits as f64 / cases as f64,
                role: role_hits as f64 / cases as f64,
            }
        };
        let passed = cases > 0
            && accuracies.agent >= MIN_AGENT_ACCURACY
            && accuracies.role >= MIN_ROLE_ACCURACY;

        Self {
            cases,
            agent_hits,
            role_hits,
            accuracies,
            passed,
            misses,
        }
    }
}

/// Parse fixture JSON from memory.
///
/// An empty fixture is structurally valid JSON but cannot produce meaningful
/// accuracies, so it is rejected before any model artifacts are loaded.
pub fn parse_fixture(bytes: &[u8]) -> Result<VerifyFixture> {
    let fixture: VerifyFixture = serde_json::from_slice(bytes)?;
    if fixture.cases.is_empty() {
        return Err(FuguError::InvalidRequest(
            "verification fixture contains no cases".to_string(),
        ));
    }
    Ok(fixture)
}

/// Load and parse a fixture from disk.
pub fn load_fixture(path: impl AsRef<Path>) -> Result<VerifyFixture> {
    parse_fixture(&std::fs::read(path)?)
}

/// Evaluate an already loaded router against an already parsed fixture.
///
/// Routing mismatches are collected in the returned report.  This function
/// returns an error only when the fixture cannot be executed (for example, an
/// empty message list or an inference failure).
pub async fn evaluate_fixture(
    router: &TrinityRouter,
    fixture: &VerifyFixture,
) -> Result<VerifyReport> {
    if fixture.cases.is_empty() {
        return Err(FuguError::InvalidRequest(
            "verification fixture contains no cases".to_string(),
        ));
    }

    let mut agent_hits = 0usize;
    let mut role_hits = 0usize;
    let mut misses = Vec::new();

    for (case_index, case) in fixture.cases.iter().enumerate() {
        let decision = router.route(&case.messages).await?;
        let actual_agent = router
            .worker_ids()
            .iter()
            .position(|worker| *worker == decision.worker_id)
            .ok_or_else(|| FuguError::Router("router selected an unknown worker".to_string()))?;
        let actual_role = role_id(decision.role);
        let agent_ok = actual_agent == case.expected.agent_id;
        let role_ok = actual_role == case.expected.role_id;

        agent_hits += usize::from(agent_ok);
        role_hits += usize::from(role_ok);
        if !agent_ok || !role_ok {
            misses.push(VerifyMiss {
                case_index,
                case_id: case.id.clone(),
                expected_agent: case.expected.agent_id,
                actual_agent,
                expected_role: case.expected.role_id,
                actual_role,
            });
        }
    }

    Ok(VerifyReport::from_counts(
        fixture.cases.len(),
        agent_hits,
        role_hits,
        misses,
    ))
}

/// Load strict real-router artifacts and evaluate the selected fixture.
///
/// The function intentionally does not turn a failed parity threshold into an
/// error.  Callers should inspect [`VerifyReport::passed`] after a successful
/// run and choose their own exit or reporting policy.
pub async fn verify(options: &VerifyOptions) -> Result<VerifyReport> {
    let fixture = load_fixture(options.fixture_path())?;
    let router = TrinityRouter::load(&options.router_config())?;
    evaluate_fixture(&router, &fixture).await
}

fn role_id(role: AgentRole) -> usize {
    match role {
        AgentRole::Worker => 0,
        AgentRole::Thinker => 1,
        AgentRole::Verifier => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::WorkerId;

    const TWO_CASE_FIXTURE: &[u8] = br#"
        {
          "schema_version": 1,
          "cases": [
            {
              "id": "single-turn",
              "messages": [{"role": "user", "content": "route me"}],
              "expected": {"agent_id": 1, "role_id": 2},
              "tags": ["ignored"],
              "notes": "also ignored"
            },
            {
              "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "draft"}
              ],
              "expected": {"agent_id": 0, "role_id": 1}
            }
          ]
        }
    "#;

    #[test]
    fn parses_fixture_from_memory() {
        let fixture = parse_fixture(TWO_CASE_FIXTURE).expect("fixture should parse");

        assert_eq!(fixture.schema_version, Some(1));
        assert_eq!(fixture.cases.len(), 2);
        assert_eq!(fixture.cases[0].id.as_deref(), Some("single-turn"));
        assert_eq!(fixture.cases[0].messages.len(), 1);
        assert_eq!(fixture.cases[0].expected.agent_id, 1);
        assert_eq!(fixture.cases[0].expected.role_id, 2);
        assert_eq!(fixture.cases[1].id, None);
        assert_eq!(fixture.cases[1].messages.len(), 2);
    }

    #[test]
    fn rejects_empty_and_incomplete_fixtures() {
        let empty = parse_fixture(br#"{"cases": []}"#).unwrap_err();
        assert!(matches!(empty, FuguError::InvalidRequest(_)));

        let incomplete = parse_fixture(br#"{"cases": [{"messages": []}]}"#).unwrap_err();
        assert!(matches!(incomplete, FuguError::Json(_)));
    }

    #[test]
    fn resolves_strict_adapted_and_base_configs() {
        let adapted = VerifyOptions::new("/models/fugu");
        assert_eq!(
            adapted.fixture_path(),
            PathBuf::from("/models/fugu").join(DEFAULT_FIXTURE_NAME)
        );
        let adapted_config = adapted.router_config();
        assert!(adapted_config.require_real);
        assert!(adapted_config.apply_svf);
        assert_eq!(
            adapted_config.model_dir,
            Some(PathBuf::from("/models/fugu/qwen3-0.6b"))
        );
        assert_eq!(
            adapted_config.head_path,
            Some(PathBuf::from("/models/fugu/router_head.safetensors"))
        );
        assert_eq!(
            adapted_config.adapted_weights_path,
            Some(PathBuf::from("/models/fugu/checkpoints"))
        );
        adapted_config
            .validate_runtime()
            .expect("adapted config should satisfy the strict contract");

        let explicit_fixture = PathBuf::from("/tmp/custom-fixture.json");
        let base = VerifyOptions {
            fixture: Some(explicit_fixture.clone()),
            no_svf: true,
            ..VerifyOptions::new("/models/fugu")
        };
        assert_eq!(base.fixture_path(), explicit_fixture);
        let base_config = base.router_config();
        assert!(base_config.require_real);
        assert!(!base_config.apply_svf);
        assert_eq!(base_config.adapted_weights_path, None);
        base_config
            .validate_runtime()
            .expect("base config should satisfy the strict contract");
    }

    #[test]
    fn reports_threshold_failure_without_returning_an_error() {
        let miss = VerifyMiss {
            case_index: 1,
            case_id: Some("miss".to_string()),
            expected_agent: 1,
            actual_agent: 2,
            expected_role: 0,
            actual_role: 0,
        };
        let report = VerifyReport::from_counts(10, 8, 10, vec![miss]);

        assert_eq!(report.accuracies.agent, 0.8);
        assert_eq!(report.accuracies.role, 1.0);
        assert!(!report.passed);
        assert_eq!(report.misses.len(), 1);
        assert!(!report.misses[0].agent_matches());
        assert!(report.misses[0].role_matches());

        let passing = VerifyReport::from_counts(20, 18, 19, Vec::new());
        assert!(passing.passed);
    }

    #[tokio::test]
    async fn evaluates_an_in_memory_fixture_and_returns_misses() {
        let worker_ids: Vec<WorkerId> = (0..3)
            .map(|index| WorkerId(format!("worker_{index}")))
            .collect();
        let router = TrinityRouter::from_random(3, &worker_ids, 16);
        let messages = vec![Message::user("deterministic mock route")];
        let actual = router.route(&messages).await.expect("mock route");
        let actual_agent = router
            .worker_ids()
            .iter()
            .position(|worker| *worker == actual.worker_id)
            .expect("known worker");
        let actual_role = role_id(actual.role);
        let fixture = VerifyFixture {
            schema_version: Some(1),
            cases: vec![
                VerifyCase {
                    id: Some("hit".to_string()),
                    messages: messages.clone(),
                    expected: ExpectedRoute {
                        agent_id: actual_agent,
                        role_id: actual_role,
                    },
                },
                VerifyCase {
                    id: Some("miss".to_string()),
                    messages,
                    expected: ExpectedRoute {
                        agent_id: (actual_agent + 1) % 3,
                        role_id: (actual_role + 1) % 3,
                    },
                },
            ],
        };

        let report = evaluate_fixture(&router, &fixture)
            .await
            .expect("mismatches should be reported, not returned as errors");
        assert_eq!(report.cases, 2);
        assert_eq!(report.agent_hits, 1);
        assert_eq!(report.role_hits, 1);
        assert_eq!(report.misses.len(), 1);
        assert_eq!(report.misses[0].case_id.as_deref(), Some("miss"));
        assert!(!report.passed);
    }

    #[tokio::test]
    #[ignore = "requires the real Qwen3/OpenFugu artifact set"]
    async fn verifies_real_artifacts_from_environment() {
        let Some(root) = std::env::var_os("FUGUFORK_ARTIFACTS") else {
            eprintln!("FUGUFORK_ARTIFACTS is not set; skipping real-artifact assertion");
            return;
        };

        let report = verify(&VerifyOptions::new(root))
            .await
            .expect("real artifact verification should execute");
        assert!(report.passed, "parity report did not pass: {report:#?}");
    }
}
