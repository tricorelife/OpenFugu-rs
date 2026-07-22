//! TRINITY Conductor — multi-round coordination loop.
//!
//! The Conductor orchestrates the full TRINITY pipeline:
//!
//! ```text
//!   User Query
//!       │
//!       ▼
//!   ┌────────────┐     ┌────────────┐     ┌────────────┐
//!   │  Round 0   │────▶│  Router    │────▶│  Worker    │
//!   │  (initial) │     │  (select)  │     │  (execute) │
//!   └────────────┘     └────────────┘     └─────┬──────┘
//!                                                │
//!       ┌────────────────────────────────────────┘
//!       ▼
//!   ┌────────────┐     ┌────────────┐     ┌────────────┐
//!   │  Round 1   │────▶│  Router    │────▶│  Verifier  │
//!   │  (verify)  │     │  (select)  │     │  (check)   │
//!   └────────────┘     └────────────┘     └─────┬──────┘
//!                                                │
//!       ┌────────────────────────────────────────┘
//!       ▼
//!     APPROVED? ──yes──▶ Return final answer
//!         │
//!        no
//!         ▼
//!     Next round …
//! ```
//!
//! Each round routes the accumulated conversation context through the TRINITY
//! router, dispatches to the selected worker, and feeds the response back into
//! the conversation. Later rounds may invoke `AgentRole::Verifier` to validate
//! output quality before accepting.

use crate::config::ConductorConfig;
use crate::router::TrinityRouter;
use crate::workers::WorkerPool;
use crate::*;

use std::sync::Arc;

use tracing::{debug, info, warn};

// ---------------------------------------------------------------------------
// Conductor
// ---------------------------------------------------------------------------

/// The TRINITY Conductor coordinates multi-round orchestration.
///
/// It holds references to the router (which selects workers) and the worker
/// pool (which executes requests), and drives the loop that routes → dispatches
/// → verifies until the output is accepted or the round budget is exhausted.
pub struct Conductor {
    router: Arc<TrinityRouter>,
    workers: Arc<WorkerPool>,
    config: ConductorConfig,
}

impl Conductor {
    /// Create a new Conductor.
    pub fn new(router: TrinityRouter, workers: WorkerPool, config: ConductorConfig) -> Self {
        Self {
            router: Arc::new(router),
            workers: Arc::new(workers),
            config,
        }
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /// Run the full TRINITY multi-round coordination loop.
    ///
    /// * `messages`   — the initial conversation (typically `[system, user]`).
    /// * `max_rounds` — hard cap on rounds; defaults to `config.max_depth`.
    ///
    /// Returns an [`OrchestrationResult`] containing every turn, the final
    /// response text, an `accepted` flag, and cumulative token usage.
    pub async fn orchestrate(
        &self,
        messages: &[Message],
        max_rounds: Option<usize>,
    ) -> Result<OrchestrationResult> {
        self.orchestrate_with_options(messages, max_rounds, &GenerationOptions::default())
            .await
    }

    /// Classic coordination with request-scoped worker generation controls.
    pub async fn orchestrate_with_options(
        &self,
        messages: &[Message],
        max_rounds: Option<usize>,
        generation: &GenerationOptions,
    ) -> Result<OrchestrationResult> {
        let limit = max_rounds.unwrap_or(self.config.max_depth);
        info!(max_rounds = limit, "Conductor orchestrate start");

        // Accumulated conversation — grows with each round.
        let mut conversation: Vec<Message> = messages.to_vec();
        let mut turns: Vec<CoordinationTurn> = Vec::new();
        let mut total_tokens: u32 = 0;
        let mut accepted = false;
        let mut final_response = String::new();
        // Accumulated solver <think>...</think> blocks (upstream reference_thoughts).
        let mut reference_thoughts: Vec<String> = Vec::new();

        for round in 0..limit {
            debug!(round, "Conductor round start");

            // On the very last allowed round, force a verifier dispatch so we
            // always get an accept/reject signal before the budget runs out.
            let force_verifier = round == limit - 1 && limit > 1 && !turns.is_empty();

            // ---- 1. Route ------------------------------------------------
            let mut decision =
                self.router.route(&conversation).await.map_err(|e| {
                    FuguError::Router(format!("routing failed at round {round}: {e}"))
                })?;

            if force_verifier {
                debug!(round, "forcing verifier role on final round");
                decision.role = AgentRole::Verifier;
            }

            debug!(
                round,
                worker = %decision.worker_id,
                role = %decision.role,
                "routing decision"
            );

            // Capture the role before `decision` is moved into the turn record.
            let active_role = decision.role;

            // ---- 2. Build dispatch messages ------------------------------
            let dispatch_messages = build_dispatch_messages(&conversation, decision.role, round);

            // ---- 3. Dispatch to worker -----------------------------------
            let response = self
                .workers
                .dispatch_with_options(
                    &decision.worker_id,
                    decision.role,
                    &dispatch_messages,
                    generation,
                )
                .await
                .map_err(|e| {
                    FuguError::Worker(format!(
                        "dispatch to {} failed at round {round}: {e}",
                        decision.worker_id
                    ))
                })?;

            // ---- 4. Accumulate tokens ------------------------------------
            if let Some(ref usage) = response.usage {
                total_tokens += usage.total_tokens;
            }

            debug!(
                round,
                worker = %response.worker_id,
                role = %response.role,
                content_len = response.content.len(),
                "worker response received"
            );

            // ---- 5. Record the turn --------------------------------------
            let turn = CoordinationTurn {
                turn_id: round,
                routing: decision,
                response: response.clone(),
            };
            turns.push(turn);

            // ---- 6. Feed response back into conversation -----------------
            final_response = response.content.clone();
            conversation.push(Message::assistant(&response.content));

            // ---- 6b. Accumulate solver <think> blocks --------------------
            // Only the Worker (solver) role contributes reference thoughts,
            // mirroring upstream: thinker/verifier turns do not update them.
            if active_role == AgentRole::Worker {
                let (_stripped, thoughts) = crate::router::extract_think_blocks(&response.content);
                reference_thoughts.extend(thoughts);
            }

            // ---- 7. Check verifier approval ------------------------------
            if turns.last().unwrap().routing.role == AgentRole::Verifier {
                if is_verification_approved(&response.content) {
                    info!(round, "verifier approved — accepting output");
                    accepted = true;
                    break;
                } else {
                    warn!(round, "verifier rejected — continuing loop");
                    // Inject a hint so the next routing pass sees the rejection.
                    conversation.push(Message::system(
                        "The previous response was rejected by the verifier. \
                         Please provide an improved answer addressing the \
                         verifier's feedback.",
                    ));
                }
            }
        }

        // If we exhausted all rounds without explicit verification, treat the
        // last response as the final answer (accepted = false signals that
        // verification was not completed).
        if !accepted && !turns.is_empty() {
            // If the very last turn was NOT a verifier turn, mark as accepted
            // anyway (best-effort) but log a warning.
            let last_role = turns.last().unwrap().routing.role;
            if last_role != AgentRole::Verifier {
                debug!("max rounds reached without verifier round — accepting last response");
                accepted = true;
            }
        }

        info!(
            rounds = turns.len(),
            accepted, total_tokens, "Conductor orchestrate complete"
        );

        Ok(OrchestrationResult {
            turns,
            final_response,
            accepted,
            total_tokens,
            reference_thoughts,
        })
    }

    /// List all model IDs available in the worker pool.
    pub fn available_models(&self) -> Vec<String> {
        self.workers
            .list_workers()
            .into_iter()
            .map(|w| {
                self.workers
                    .get_worker(&w)
                    .map(|info| info.model_name.clone())
                    .unwrap_or_else(|| w.0.clone())
            })
            .collect()
    }

    /// Single-shot routing — route once and return the worker response.
    ///
    /// No multi-round coordination; this is the simple path for queries that
    /// do not need verification.
    pub async fn simple_route(&self, messages: &[Message]) -> Result<WorkerResponse> {
        debug!("Conductor simple_route");

        let decision = self
            .router
            .route(messages)
            .await
            .map_err(|e| FuguError::Router(format!("routing failed: {e}")))?;

        debug!(
            worker = %decision.worker_id,
            role = %decision.role,
            "simple_route decision"
        );

        let response = self
            .workers
            .dispatch(&decision.worker_id, decision.role, messages)
            .await
            .map_err(|e| {
                FuguError::Worker(format!("dispatch to {} failed: {e}", decision.worker_id))
            })?;

        Ok(response)
    }

    /// Per-step TRINITY coordination loop (upstream OpenFugu `Coordinator`).
    ///
    /// Unlike [`orchestrate`](Self::orchestrate), the router is consulted
    /// **every step**, and each role receives a role-specific message built
    /// from the verified prompt constants in [`crate::prompts`]:
    ///
    /// * **Worker (solver)** — answers the query, seeded with accumulated
    ///   `<reference_thought_N>` blocks and any pending thinker suggestion.
    /// * **Thinker** — analyses progress; may emit `<suggestion>` and
    ///   `<suggested_role>` to steer the next step.
    /// * **Verifier** — replies `ACCEPT` / `REJECT`; `ACCEPT` ends the loop.
    ///
    /// `agent_mask` optionally restricts routing to a k-of-n worker subset.
    pub async fn coordinate_perstep(
        &self,
        messages: &[Message],
        max_turns: Option<usize>,
        agent_mask: Option<&AgentMask>,
    ) -> Result<RunResult> {
        self.coordinate_perstep_with_options(
            messages,
            max_turns,
            agent_mask,
            &GenerationOptions::default(),
            true,
        )
        .await
    }

    /// Per-step coordination with worker controls and selectable routing mode.
    /// Serving uses `sample_routes=true`; evaluation/training uses argmax.
    pub async fn coordinate_perstep_with_options(
        &self,
        messages: &[Message],
        max_turns: Option<usize>,
        agent_mask: Option<&AgentMask>,
        generation: &GenerationOptions,
        sample_routes: bool,
    ) -> Result<RunResult> {
        let limit = max_turns.unwrap_or(self.router.config().max_turns).max(1);
        let query = extract_query(messages);
        info!(max_turns = limit, "per-step coordinate start");

        // Upstream routes a two-message transcript on every step: the router
        // system prompt plus one evolving user observation. Only solver
        // thoughts are appended to that observation.
        let router_system = crate::prompts::ROUTER_SYSTEM_PROMPT
            .replace("{num_agents}", &self.router.num_workers().to_string());
        let mut router_observation = query.clone();
        let mut turns_log: Vec<Turn> = Vec::new();
        let mut reference_thoughts: Vec<String> = Vec::new();
        let mut latest_response = String::new();
        let mut final_text = String::new();
        let mut forced_role: Option<AgentRole> = None;
        let mut pending_suggestion: Option<String> = None;
        let mut terminated_by = TerminationReason::MaxTurns;

        for turn in 0..limit {
            // ---- Route (per-step) ---------------------------------------
            let routing_messages = [
                Message::system(&router_system),
                Message::user(&router_observation),
            ];
            let decision = if sample_routes {
                self.router
                    .route_with_mask_sampled(&routing_messages, agent_mask)
                    .await
            } else {
                self.router
                    .route_with_mask(&routing_messages, agent_mask)
                    .await
            }
            .map_err(|e| FuguError::Router(format!("routing failed at turn {turn}: {e}")))?;

            // A thinker's <suggested_role> overrides the routed role for the
            // immediately following step.
            let mut role = forced_role.take().unwrap_or(decision.role);
            // A verifier has nothing meaningful to inspect before the first
            // solver response. The reference mini implementation suppresses
            // this cold-verifier no-op and performs useful work instead.
            if role == AgentRole::Verifier && latest_response.is_empty() {
                role = AgentRole::Worker;
            }
            let worker_id = decision.worker_id.clone();
            let agent_id = self
                .router
                .worker_ids()
                .iter()
                .position(|w| *w == worker_id)
                .unwrap_or(0);

            // ---- Build role-specific messages ---------------------------
            let dispatch_messages = build_role_messages(
                role,
                &query,
                &latest_response,
                &reference_thoughts,
                pending_suggestion.as_deref(),
            );

            // ---- Dispatch ------------------------------------------------
            let response = self
                .workers
                .dispatch_with_options(&worker_id, role, &dispatch_messages, generation)
                .await
                .map_err(|e| {
                    FuguError::Worker(format!(
                        "dispatch to {worker_id} failed at turn {turn}: {e}"
                    ))
                })?;
            let reply = response.content.clone();

            turns_log.push(Turn {
                turn,
                agent_id,
                role_name: role.to_string(),
                reply: reply.clone(),
                usage: response.usage.clone(),
            });

            match role {
                AgentRole::Worker => {
                    let (_stripped, thoughts) = crate::router::extract_think_blocks(&reply);
                    // core.py uses the first <think> block; if the model emits
                    // no tags, the complete reply becomes the routing thought.
                    let thought = thoughts.into_iter().next().unwrap_or_else(|| {
                        reply
                            .replace("<think>", "")
                            .replace("</think>", "")
                            .trim()
                            .to_string()
                    });
                    if !thought.is_empty() {
                        let ref_id = reference_thoughts.len();
                        router_observation.push_str(&format!(
                            "\n<reference_thought_{ref_id}>{thought}</reference_thought_{ref_id}>"
                        ));
                        reference_thoughts.push(thought);
                    }
                    // The full solver response (including any think block) is
                    // what the verifier receives and what becomes the answer.
                    latest_response = reply.clone();
                    final_text = reply;
                    pending_suggestion = None; // consumed by the solver
                }
                AgentRole::Thinker => {
                    if let Some(r) = crate::router::parse_suggested_role(&reply) {
                        forced_role = Some(r);
                    }
                    pending_suggestion = crate::router::parse_suggestion(&reply);
                }
                AgentRole::Verifier => match parse_accept_reject(&reply) {
                    Some(true) => {
                        info!(turn, "verifier ACCEPT — terminating");
                        terminated_by = TerminationReason::VerifierAccept;
                        if final_text.is_empty() {
                            final_text = latest_response.clone();
                        }
                        break;
                    }
                    Some(false) => {
                        // The reference loop simply routes the next turn again;
                        // REJECT is not an implicit forced-solver override.
                        warn!(turn, "verifier REJECT — continuing coordination");
                    }
                    None => {
                        warn!(turn, "verifier produced no ACCEPT/REJECT verdict");
                    }
                },
            }
        }

        if final_text.is_empty() {
            final_text = latest_response;
        }

        info!(
            turns = turns_log.len(),
            terminated_by = %terminated_by,
            "per-step coordinate complete"
        );

        Ok(RunResult {
            final_text,
            turns: turns_log,
            terminated_by,
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build the message list sent to the dispatched worker, optionally prepending
/// a role-specific system prompt.
fn build_dispatch_messages(
    conversation: &[Message],
    role: AgentRole,
    _round: usize,
) -> Vec<Message> {
    let system_prompt = match role {
        AgentRole::Verifier => Some(
            "You are a verification agent. Your task is to review the most \
             recent assistant response for correctness, completeness, and \
             quality.\n\n\
             - If the response is correct and complete, begin your reply with \
             APPROVED and then explain why.\n\
             - If the response has issues, begin your reply with REJECTED and \
             then list the specific problems that must be fixed.",
        ),
        AgentRole::Thinker => Some(
            "You are a reasoning agent. Provide detailed step-by-step \
             analysis and chain-of-thought reasoning for the given query. \
             Focus on depth and logical rigor.",
        ),
        AgentRole::Worker => None,
    };

    match system_prompt {
        Some(prompt) => {
            let mut msgs = Vec::with_capacity(conversation.len() + 1);
            msgs.push(Message::system(prompt));
            msgs.extend_from_slice(conversation);
            msgs
        }
        None => conversation.to_vec(),
    }
}

/// Heuristic check for verifier approval.
///
/// Looks for the `APPROVED` keyword at the start of the response (case-
/// insensitive, allowing for leading whitespace). Falls back to a broader
/// keyword scan if the prefix is not found.
fn is_verification_approved(content: &str) -> bool {
    let trimmed = content.trim_start().to_uppercase();

    // Strong signal: response starts with APPROVED
    if trimmed.starts_with("APPROVED") {
        return true;
    }

    // Fallback: scan for approval phrases anywhere in the response.
    let lower = content.to_lowercase();
    lower.contains("approved")
        || lower.contains("looks correct")
        || lower.contains("looks good")
        || lower.contains("the response is correct")
        || lower.contains("the answer is correct")
        || lower.contains("verification passed")
}

/// Extract the query text — the content of the last user message, falling
/// back to the last message of any role.
fn extract_query(messages: &[Message]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .or_else(|| messages.last())
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

/// Build the role-specific message list from the verified prompt constants.
///
/// All roles share [`crate::prompts::SYSTEM_PROMPT`]; the role distinction
/// lives in how the USER message is constructed (upstream `_format_*_messages`).
fn build_role_messages(
    role: AgentRole,
    query: &str,
    latest_response: &str,
    _reference_thoughts: &[String],
    suggestion: Option<&str>,
) -> Vec<Message> {
    use crate::prompts::{SYSTEM_PROMPT, THINKER_PROMPT, VERIFICATION_PROMPT};

    let user = match role {
        AgentRole::Worker => {
            let mut u = query.to_string();
            if let Some(s) = suggestion {
                u.push_str(&format!(
                    "when drafting your response, thinking of following:\n<suggestion>{s}</suggestion>"
                ));
            }
            u
        }
        AgentRole::Thinker => {
            let mut info = query.to_string();
            if !latest_response.is_empty() {
                info.push_str("\n\nCurrent response:\n");
                info.push_str(latest_response);
            }
            THINKER_PROMPT.replace("{info}", &info)
        }
        AgentRole::Verifier => {
            let mut prompt = VERIFICATION_PROMPT
                .replace("{query}", query)
                .replace("{response}", latest_response);
            if let Some(s) = suggestion {
                prompt.push_str("These are useful suggestions when drafting your response:\n");
                prompt.push_str(&format!("<suggestion>{s}</suggestion>"));
            }
            prompt
        }
    };

    vec![Message::system(SYSTEM_PROMPT), Message::user(user)]
}

/// Parse a verifier verdict. Returns `Some(true)` for ACCEPT, `Some(false)`
/// for REJECT, and `None` if neither keyword is a leading verdict.
fn parse_accept_reject(text: &str) -> Option<bool> {
    let leading = text.trim_start().to_uppercase();
    if leading.starts_with("ACCEPT") {
        return Some(true);
    }
    if leading.starts_with("REJECT") {
        return Some(false);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verification_approved_prefix() {
        assert!(is_verification_approved(
            "APPROVED: The response is correct."
        ));
        assert!(is_verification_approved("  APPROVED — all good."));
        assert!(is_verification_approved("approved: looks fine."));
    }

    #[test]
    fn test_verification_approved_fallback() {
        assert!(is_verification_approved(
            "After review, the response looks correct and complete."
        ));
        assert!(is_verification_approved(
            "Verification passed. The answer is accurate."
        ));
    }

    #[test]
    fn test_verification_rejected() {
        assert!(!is_verification_approved(
            "REJECTED: The response contains factual errors."
        ));
        assert!(!is_verification_approved(
            "The answer is missing key details about X."
        ));
    }

    #[test]
    fn test_build_dispatch_messages_worker() {
        let conversation = vec![Message::user("hello")];
        let msgs = build_dispatch_messages(&conversation, AgentRole::Worker, 0);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::User);
    }

    #[test]
    fn test_build_dispatch_messages_verifier() {
        let conversation = vec![Message::user("What is 2+2?"), Message::assistant("4")];
        let msgs = build_dispatch_messages(&conversation, AgentRole::Verifier, 1);
        // Should have: system prompt + user + assistant
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, Role::System);
        assert!(msgs[0].content.contains("verification agent"));
    }

    #[test]
    fn test_build_dispatch_messages_thinker() {
        let conversation = vec![Message::user("Explain gravity.")];
        let msgs = build_dispatch_messages(&conversation, AgentRole::Thinker, 0);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, Role::System);
        assert!(msgs[0].content.contains("reasoning agent"));
    }

    // ----- per-step coordinator helpers -----------------------------------

    #[test]
    fn test_parse_accept_reject_prefix() {
        assert_eq!(parse_accept_reject("ACCEPT: looks good"), Some(true));
        assert_eq!(parse_accept_reject("  accept — fine"), Some(true));
        assert_eq!(parse_accept_reject("REJECT: has errors"), Some(false));
        assert_eq!(parse_accept_reject("reject, incomplete"), Some(false));
        assert_eq!(parse_accept_reject("I am unsure about this"), None);
    }

    #[test]
    fn test_parse_accept_reject_requires_leading_verdict() {
        // Mentioning a verdict later in analysis must not terminate the run.
        assert_eq!(
            parse_accept_reject("The plan: first reject bad ideas, then accept"),
            None
        );
    }

    #[test]
    fn test_build_role_messages_worker() {
        let thoughts = vec!["step one reasoning".to_string()];
        let msgs = build_role_messages(
            AgentRole::Worker,
            "What is 2+2?",
            "",
            &thoughts,
            Some("focus on arithmetic"),
        );
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, Role::System);
        assert!(msgs[0].content.contains("helpful assistant"));
        assert_eq!(msgs[1].role, Role::User);
        assert!(msgs[1].content.contains("What is 2+2?"));
        assert!(!msgs[1].content.contains("reference_thought"));
        assert!(msgs[1].content.contains("focus on arithmetic"));
    }

    #[test]
    fn test_build_role_messages_thinker_fills_info() {
        let msgs = build_role_messages(
            AgentRole::Thinker,
            "Explain gravity",
            "Gravity is a force.",
            &[],
            None,
        );
        assert!(msgs[1].content.contains("Explain gravity"));
        assert!(msgs[1].content.contains("Gravity is a force."));
        assert!(!msgs[1].content.contains("{info}"));
    }

    #[test]
    fn test_build_role_messages_verifier_fills_query_response() {
        let msgs = build_role_messages(
            AgentRole::Verifier,
            "What is 2+2?",
            "The answer is 4.",
            &[],
            None,
        );
        assert!(msgs[1].content.contains("What is 2+2?"));
        assert!(msgs[1].content.contains("The answer is 4."));
        assert!(!msgs[1].content.contains("{query}"));
        assert!(!msgs[1].content.contains("{response}"));
        assert!(msgs[1].content.to_uppercase().contains("ACCEPT"));
    }

    #[test]
    fn test_extract_query_prefers_last_user() {
        let messages = vec![
            Message::system("sys"),
            Message::user("first"),
            Message::assistant("reply"),
            Message::user("second"),
        ];
        assert_eq!(extract_query(&messages), "second");
    }

    #[test]
    fn test_extract_query_fallback_to_last() {
        let messages = vec![Message::system("only system")];
        assert_eq!(extract_query(&messages), "only system");
    }
}
