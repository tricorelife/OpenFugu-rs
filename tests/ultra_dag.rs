//! End-to-end tests for the Fugu-Ultra (Conductor) line.
//!
//! The unit tests in `src/ultra/mod.rs` cover the planning primitives in
//! isolation (`parse_workflow`, `topo_order`, `LocalConductor::plan`,
//! `build_step_messages`). Nothing exercised the whole chain
//! plan → validate → topological execution → access_list injection → result.
//!
//! Two pools are used here:
//!
//! * `WorkerPool::from_ids` — `WorkerBackend::Mock`, no network. Fast, used for
//!   structural assertions and error paths.
//! * A `wiremock` server whose responder **echoes the user message back as the
//!   assistant reply**. Because each step's reply is then literally the prompt
//!   that step received, visibility injection can be asserted directly instead
//!   of being inferred.

use std::sync::Arc;

use fugufork::{
    config::{WorkerConfig, WorkersConfig},
    types::{WorkerId, WorkflowDescriptor},
    ultra::{DagExecutor, LocalConductor, UltraOrchestrator},
    workers::WorkerPool,
};
use serde_json::json;
use wiremock::{
    matchers::{method, path},
    Mock, MockServer, Request, Respond, ResponseTemplate,
};

const QUERY: &str = "Explain why the sky is blue.";

fn worker_ids(n: usize) -> Vec<WorkerId> {
    (0..n).map(|i| WorkerId(format!("w{i}"))).collect()
}

/// Mock-backed executor: deterministic, offline.
fn mock_executor(n: usize) -> DagExecutor {
    let ids = worker_ids(n);
    let pool = WorkerPool::from_ids(ids.clone());
    DagExecutor::new(Arc::new(pool), ids)
}

/// A linear chain: 0 → 1 → 2.
fn chain_workflow() -> WorkflowDescriptor {
    WorkflowDescriptor {
        model_ids: vec![0, 1, 2],
        subtasks: vec![
            "Gather the relevant physics.".to_string(),
            "Critique the gathered physics.".to_string(),
            "Synthesise a final answer.".to_string(),
        ],
        access_list: vec![vec![], vec![0], vec![1]],
    }
}

/// A diamond: 0 fans out to 1 and 2, which both feed 3.
/// Step 3 must NOT see step 0 directly — only through 1 and 2.
fn diamond_workflow() -> WorkflowDescriptor {
    WorkflowDescriptor {
        model_ids: vec![0, 1, 2, 0],
        subtasks: vec![
            "ROOT-TASK".to_string(),
            "LEFT-TASK".to_string(),
            "RIGHT-TASK".to_string(),
            "SINK-TASK".to_string(),
        ],
        access_list: vec![vec![], vec![0], vec![0], vec![1, 2]],
    }
}

// ------------------------------------------------------- structural execution

#[tokio::test]
async fn chain_workflow_executes_every_step() {
    let result = mock_executor(3)
        .execute(&chain_workflow(), QUERY)
        .await
        .expect("chain workflow executes");

    assert_eq!(result.steps.len(), 3);
    for step in &result.steps {
        assert!(
            !step.reply.is_empty(),
            "step {} produced no reply",
            step.idx
        );
    }
}

#[tokio::test]
async fn steps_preserve_the_planned_dag() {
    let workflow = diamond_workflow();
    let result = mock_executor(3)
        .execute(&workflow, QUERY)
        .await
        .expect("diamond workflow executes");

    assert_eq!(result.steps.len(), workflow.model_ids.len());
    for (i, step) in result.steps.iter().enumerate() {
        assert_eq!(step.idx, i, "steps are returned in original index order");
        assert_eq!(
            step.agent_id, workflow.model_ids[i],
            "step {i} kept its planned worker slot"
        );
        assert_eq!(
            step.sees, workflow.access_list[i],
            "step {i} kept its planned dependencies"
        );
        assert_eq!(
            step.subtask, workflow.subtasks[i],
            "step {i} kept its planned subtask"
        );
    }
    // Returned workflow is the one that was executed.
    assert_eq!(result.workflow.model_ids, workflow.model_ids);
    assert_eq!(result.workflow.access_list, workflow.access_list);
}

#[tokio::test]
async fn final_text_is_the_last_authored_step() {
    let result = mock_executor(3)
        .execute(&diamond_workflow(), QUERY)
        .await
        .expect("diamond workflow executes");

    let sink = result.steps.last().expect("workflow has steps");
    assert_eq!(
        result.final_text, sink.reply,
        "final_text is the sink step's reply"
    );
    assert!(!result.final_text.is_empty());
}

/// The mock worker embeds its own id in the reply, so slot → worker mapping is
/// observable end-to-end rather than only in the plan.
#[tokio::test]
async fn worker_slots_map_to_the_configured_workers() {
    let workflow = diamond_workflow();
    let ids = worker_ids(3);
    let result = mock_executor(3)
        .execute(&workflow, QUERY)
        .await
        .expect("diamond workflow executes");

    for step in &result.steps {
        let expected = &ids[workflow.model_ids[step.idx]];
        assert!(
            step.reply.contains(&expected.0),
            "step {} ran on slot {} so its reply should come from {}, got: {}",
            step.idx,
            step.agent_id,
            expected.0,
            step.reply
        );
    }
}

// ----------------------------------------------------- orchestrator (planning)

#[tokio::test]
async fn local_conductor_plans_and_executes_end_to_end() {
    let orchestrator = UltraOrchestrator::new(LocalConductor, mock_executor(3));
    let result = orchestrator.run(QUERY).await.expect("ultra run succeeds");

    assert!(
        !result.workflow.model_ids.is_empty(),
        "the planner produced a workflow"
    );
    assert_eq!(result.steps.len(), result.workflow.model_ids.len());
    assert!(!result.final_text.is_empty(), "a final answer was produced");

    // Every planned slot is within the pool, and every dependency points
    // backwards to a real step.
    for (i, deps) in result.workflow.access_list.iter().enumerate() {
        for &d in deps {
            assert!(
                d < result.workflow.model_ids.len(),
                "step {i} depends on out-of-range step {d}"
            );
        }
    }
}

#[tokio::test]
async fn local_conductor_scales_to_a_single_worker_pool() {
    let orchestrator = UltraOrchestrator::new(LocalConductor, mock_executor(1));
    let result = orchestrator
        .run(QUERY)
        .await
        .expect("ultra run succeeds with one worker");

    assert!(
        result.workflow.model_ids.iter().all(|&m| m == 0),
        "a one-worker pool can only use slot 0"
    );
    assert!(!result.final_text.is_empty());
}

/// Regression guard for a real defect: `LocalConductor` authors generic
/// subtasks ("produce a first, complete answer to the query") that never
/// restate the question, so if the executor drops the query the whole Ultra
/// line becomes unanswerable — every worker is asked about "the query" without
/// ever being told what it is. Asserted over the real planner + HTTP path.
#[tokio::test]
async fn the_planned_pipeline_delivers_the_user_question_to_every_step() {
    let server = marker_server().await;
    let orchestrator = UltraOrchestrator::new(LocalConductor, http_executor(&server, 3));
    orchestrator.run(QUERY).await.expect("ultra run succeeds");

    let prompts = received_prompts(&server).await;
    assert!(!prompts.is_empty(), "the planner produced at least one step");

    for (i, prompt) in prompts.iter().enumerate() {
        assert!(
            prompt.contains(QUERY),
            "step {i} was dispatched without the user question:\n{prompt}"
        );
    }
}

// -------------------------------------------------------------- error paths

#[tokio::test]
async fn workflow_worker_slots_wrap_modulo_pool_size() {
    let workflow = WorkflowDescriptor {
        model_ids: vec![0, 7], // pool only has 3 slots
        subtasks: vec!["a".to_string(), "b".to_string()],
        access_list: vec![vec![], vec![0]],
    };

    let result = mock_executor(3)
        .execute(&workflow, QUERY)
        .await
        .expect("upstream maps authored slots modulo the available pool");
    assert_eq!(result.steps[1].agent_id, 1, "7 % 3 = 1");
    assert!(
        result.steps[1].reply.contains("w1"),
        "the wrapped step should execute on worker w1"
    );
}

/// Cycles are prevented *structurally*: `validate_workflow` requires every
/// dependency to point at an earlier index, so a cycle can never be built in
/// the first place. This pins that contract — it is the real cycle guard, and
/// it is why `topo_order` never has to reject one on the `execute` path.
#[tokio::test]
async fn forward_references_are_rejected() {
    let workflow = WorkflowDescriptor {
        model_ids: vec![0, 1],
        subtasks: vec!["a".to_string(), "b".to_string()],
        access_list: vec![vec![1], vec![0]], // step 0 would need step 1 first
    };

    let err = mock_executor(2)
        .execute(&workflow, QUERY)
        .await
        .expect_err("a forward reference is not a valid DAG declaration");
    let msg = err.to_string();
    assert!(
        msg.contains("step 0") && msg.contains("earlier steps"),
        "error should explain the earlier-steps-only rule, got: {msg}"
    );
}

/// A step may not depend on itself.
#[tokio::test]
async fn self_reference_is_rejected() {
    let workflow = WorkflowDescriptor {
        model_ids: vec![0],
        subtasks: vec!["a".to_string()],
        access_list: vec![vec![0]],
    };

    let err = mock_executor(1)
        .execute(&workflow, QUERY)
        .await
        .expect_err("a step cannot consume its own result");
    assert!(err.to_string().contains("earlier steps"));
}

#[tokio::test]
async fn execution_without_workers_is_rejected() {
    let pool = WorkerPool::from_ids(vec![]);
    let executor = DagExecutor::new(Arc::new(pool), vec![]);

    let err = executor
        .execute(&chain_workflow(), QUERY)
        .await
        .expect_err("an empty pool cannot execute anything");
    assert!(
        err.to_string().to_lowercase().contains("no workers"),
        "error should say the pool is empty, got: {err}"
    );
}

#[tokio::test]
async fn ragged_workflow_lists_are_rejected() {
    // The three lists must be the same length.
    let workflow = WorkflowDescriptor {
        model_ids: vec![0, 1],
        subtasks: vec!["only one subtask".to_string()],
        access_list: vec![vec![], vec![0]],
    };

    let err = mock_executor(2)
        .execute(&workflow, QUERY)
        .await
        .expect_err("ragged 3-list workflow is invalid");
    assert!(!err.to_string().is_empty());
}

// ----------------------------------------------- real HTTP: visibility & order

/// Replies with a short opaque marker (`REPLY#0`, `REPLY#1`, …).
///
/// Deliberately *not* an echo: if a reply contained the prompt, then a
/// downstream step's prompt would transitively contain every upstream tag and
/// subtask, and visibility assertions could not distinguish "handed to me
/// directly" from "reached me through a parent".
#[derive(Default)]
struct MarkerReply {
    counter: std::sync::atomic::AtomicUsize,
}

impl Respond for MarkerReply {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        let n = self
            .counter
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": format!("REPLY#{n}") },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
        }))
    }
}

/// The exact user prompts the workers received, in dispatch order.
async fn received_prompts(server: &MockServer) -> Vec<String> {
    server
        .received_requests()
        .await
        .expect("wiremock recorded the requests")
        .iter()
        .map(|r| {
            let body: serde_json::Value = serde_json::from_slice(&r.body).expect("json body");
            body["messages"]
                .as_array()
                .and_then(|m| m.iter().find(|m| m["role"] == "user"))
                .and_then(|m| m["content"].as_str())
                .unwrap_or_default()
                .to_string()
        })
        .collect()
}

/// Build an HTTP-backed pool of `n` workers, all pointed at `server`.
fn http_executor(server: &MockServer, n: usize) -> DagExecutor {
    let pool_cfg: Vec<WorkerConfig> = (0..n)
        .map(|i| WorkerConfig {
            id: format!("w{i}"),
            name: format!("worker {i}"),
            provider: "openai".to_string(),
            model: format!("test-model-{i}"),
            api_url: Some(server.uri()),
            api_key: Some("test-key".to_string()),
            api_key_env: None,
            options: Default::default(),
        })
        .collect();

    let config = WorkersConfig {
        pool: pool_cfg,
        ..WorkersConfig::default()
    };
    let pool = WorkerPool::new(&config).expect("http worker pool builds");
    DagExecutor::new(Arc::new(pool), worker_ids(n))
}

async fn marker_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(MarkerReply::default())
        .mount(&server)
        .await;
    server
}

/// The core Fugu-Ultra guarantee: a step is handed exactly the results named in
/// its `access_list` — no more, no less. Asserted against the real prompts the
/// workers received, not against anything the executor reports about itself.
#[tokio::test]
async fn each_step_is_handed_only_its_declared_dependencies() {
    let server = marker_server().await;
    http_executor(&server, 3)
        .execute(&diamond_workflow(), QUERY)
        .await
        .expect("diamond workflow executes over HTTP");

    let prompts = received_prompts(&server).await;
    assert_eq!(prompts.len(), 4, "one request per step");

    let workflow = diamond_workflow();
    // access_list = [[], [0], [0], [1, 2]]
    let expected: [&[usize]; 4] = [&[], &[0], &[0], &[1, 2]];

    for (i, prompt) in prompts.iter().enumerate() {
        for j in 0..4usize {
            let agent = workflow.model_ids[j];
            let subtask_tag = format!(
                "<Subtask assigned to Agent {agent}>{}</Subtask assigned to Agent {agent}>",
                workflow.subtasks[j]
            );
            let reply_tag = format!("<Agent {agent} response>REPLY#{j}</Agent {agent} response>");
            let should_see = expected[i].contains(&j);
            assert_eq!(
                prompt.contains(&subtask_tag),
                should_see,
                "step {i} {} step {j}'s subtask (access_list says {:?})",
                if should_see {
                    "should have been handed"
                } else {
                    "must NOT have been handed"
                },
                expected[i]
            );
            assert_eq!(
                prompt.contains(&reply_tag),
                should_see,
                "step {i} visibility for step {j}'s reply must match access_list"
            );
        }
    }

    // The sink reaches step 0 only transitively, never directly.
    assert!(
        !prompts[3].contains("ROOT-TASK") && !prompts[3].contains("REPLY#0"),
        "the sink must not be given the root's result directly"
    );
}

#[tokio::test]
async fn every_step_receives_the_query_its_subtask_and_only_authorized_context() {
    let server = marker_server().await;
    let workflow = diamond_workflow();
    http_executor(&server, 3)
        .execute(&workflow, QUERY)
        .await
        .expect("diamond workflow executes over HTTP");

    let prompts = received_prompts(&server).await;

    let expected: [&[usize]; 4] = [&[], &[0], &[0], &[1, 2]];
    for (i, prompt) in prompts.iter().enumerate() {
        // Regression guard: planners are not required to restate the question
        // inside each subtask (LocalConductor authors "answer the query"), so
        // dropping the query here makes every step unanswerable.
        assert!(
            prompt.contains(QUERY),
            "step {i} must receive the original user question"
        );
        assert!(
            prompt.contains(&format!("Your subtask: {}", workflow.subtasks[i])),
            "step {i} should receive its own subtask"
        );
        for (j, other) in workflow.subtasks.iter().enumerate() {
            if i != j && !expected[i].contains(&j) {
                assert!(
                    !prompt.contains(other),
                    "step {i} must not be given unauthorized step {j}'s subtask"
                );
            }
        }
    }
}

/// Because `validate_workflow` forbids forward references, a valid workflow is
/// already in dependency order and the executor dispatches 0, 1, 2, … — each
/// step's producers having already run.
#[tokio::test]
async fn steps_are_dispatched_in_declaration_order_after_their_producers() {
    let server = marker_server().await;
    let workflow = WorkflowDescriptor {
        model_ids: vec![0, 0, 0],
        subtasks: vec![
            "TASK-ALPHA".to_string(),
            "TASK-BETA".to_string(),
            "TASK-GAMMA".to_string(),
        ],
        access_list: vec![vec![], vec![0], vec![0, 1]],
    };

    http_executor(&server, 1)
        .execute(&workflow, QUERY)
        .await
        .expect("workflow executes over HTTP");

    let prompts = received_prompts(&server).await;
    assert_eq!(prompts.len(), 3, "one request per step");

    for (prompt, expected) in prompts
        .iter()
        .zip(["TASK-ALPHA", "TASK-BETA", "TASK-GAMMA"])
    {
        assert!(prompt.contains(&format!("Your subtask: {expected}")));
    }

    // Every producer had already replied by the time its consumer ran.
    assert!(!prompts[0].contains("<Agent "));
    assert!(prompts[1].contains("REPLY#"), "step 1 got step 0's reply");
    assert!(
        prompts[2].contains("<Agent 0 response>")
            && prompts[2].matches("<Agent 0 response>").count() == 2,
        "step 2 got both producers' replies"
    );
}

/// An upstream failure must surface with the step and worker that failed,
/// rather than being swallowed into an empty answer.
#[tokio::test]
async fn upstream_failure_is_reported_with_step_context() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(500).set_body_string("upstream exploded"))
        .mount(&server)
        .await;

    let err = http_executor(&server, 1)
        .execute(
            &WorkflowDescriptor {
                model_ids: vec![0],
                subtasks: vec!["only step".to_string()],
                access_list: vec![vec![]],
            },
            QUERY,
        )
        .await
        .expect_err("a 500 from the worker must fail the DAG");

    let msg = err.to_string();
    assert!(
        msg.contains("step 0") && msg.contains("w0"),
        "error should name the failing step and worker, got: {msg}"
    );
}
