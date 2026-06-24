// Scripted, ML-free tests pinning the load-bearing step_trinity behaviours.
// A ScriptedRouter returns a preset decision sequence and records the router
// observation it saw each turn; a ScriptedWorker returns canned replies. This
// is the "Coordinator scripted e2e" Codex asked for — it exercises every branch
// without a real LLM.

use std::cell::RefCell;
use std::rc::Rc;

use fugu_coordinator::Coordinator;
use fugu_core::{Message, Role, RouteDecision, Router, Worker};
use fugu_workers::MockWorker;

struct ScriptedRouter {
    decisions: Vec<(usize, Role)>,
    idx: usize,
    seen_obs: Rc<RefCell<Vec<String>>>,
}

impl ScriptedRouter {
    fn new(decisions: Vec<(usize, Role)>, seen_obs: Rc<RefCell<Vec<String>>>) -> Self {
        ScriptedRouter {
            decisions,
            idx: 0,
            seen_obs,
        }
    }
}

impl Router for ScriptedRouter {
    fn route(&mut self, messages: &[Message], _sample: bool, _mask: Option<&[bool]>) -> Result<RouteDecision, String> {
        // the router conditions on [system, {user: obs}] — record obs (messages[1])
        self.seen_obs.borrow_mut().push(messages[1].content.clone());
        let i = self.idx.min(self.decisions.len() - 1); // clamp -> last decision repeats
        self.idx += 1;
        let (agent_id, role) = self.decisions[i];
        Ok(RouteDecision {
            agent_id,
            role_id: role.id(),
            role_name: role,
            agent_logits: vec![],
            role_logits: vec![],
        })
    }
}

struct ScriptedWorker {
    replies: Vec<String>,
    idx: usize,
}

impl ScriptedWorker {
    fn new(replies: Vec<&str>) -> Self {
        ScriptedWorker {
            replies: replies.into_iter().map(String::from).collect(),
            idx: 0,
        }
    }
}

impl Worker for ScriptedWorker {
    fn call(&mut self, _hint: &str, _messages: &[Message], _agent_id: usize) -> Result<String, String> {
        let i = self.idx.min(self.replies.len() - 1);
        self.idx += 1;
        Ok(self.replies[i].clone())
    }
}

fn coord<R: Router, W: Worker>(router: R, worker: W) -> Coordinator<R, W> {
    let mut c = Coordinator::new(router, worker);
    c.sample = false; // deterministic for tests
    c
}

#[test]
fn cold_verifier_is_suppressed_to_worker() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    // turn 0 routes Verifier with no solver yet -> becomes Worker; turn 1 verifier accepts
    let router = ScriptedRouter::new(
        vec![(0, Role::Verifier), (1, Role::Verifier)],
        seen.clone(),
    );
    let worker = ScriptedWorker::new(vec!["solved it", "ACCEPT good"]);
    let mut c = coord(router, worker);
    let res = c.run("q").unwrap();
    assert_eq!(res.turns[0].role, Role::Worker); // re-routed
    assert_eq!(res.terminated_by, "verifier_accept");
    assert_eq!(res.final_answer, "solved it");
}

#[test]
fn cold_verifier_terminates_when_not_suppressed() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let router = ScriptedRouter::new(vec![(0, Role::Verifier)], seen);
    let worker = ScriptedWorker::new(vec!["unused"]);
    let mut c = coord(router, worker);
    c.suppress_cold_verifier = false; // raw step_trinity
    let res = c.run("q").unwrap();
    assert_eq!(res.terminated_by, "verifier_no_response");
    assert!(res.turns.is_empty());
}

#[test]
fn worker_then_verifier_accept() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let router = ScriptedRouter::new(vec![(3, Role::Worker), (1, Role::Verifier)], seen);
    let worker = ScriptedWorker::new(vec!["the answer is 72", "ACCEPT — correct"]);
    let mut c = coord(router, worker);
    let res = c.run("q").unwrap();
    assert_eq!(res.terminated_by, "verifier_accept");
    assert_eq!(res.final_answer, "the answer is 72");
    assert_eq!(res.turns.len(), 2);
}

#[test]
fn reaches_max_turns_when_never_accepted() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    // always Worker -> never an ACCEPT -> max_turns
    let router = ScriptedRouter::new(vec![(0, Role::Worker)], seen);
    let worker = ScriptedWorker::new(vec!["partial work"]);
    let mut c = coord(router, worker);
    c.max_turns = 3;
    let res = c.run("q").unwrap();
    assert_eq!(res.terminated_by, "max_turns");
    assert_eq!(res.turns.len(), 3);
    assert_eq!(res.final_answer, "partial work");
}

#[test]
fn thinker_suggested_role_overrides_next_turn() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    // turn 0: head says Worker, but we make it a Thinker that suggests verifier;
    // turn 1: head says Worker, but suggested_role override forces Verifier.
    // Wait — we need a solver response before the verifier can accept, so:
    // turn 0 Worker (solve), turn 1 Thinker (suggest verifier), turn 2 head=Worker but overridden to Verifier.
    let router = ScriptedRouter::new(
        vec![(0, Role::Worker), (2, Role::Thinker), (5, Role::Worker)],
        seen,
    );
    let worker = ScriptedWorker::new(vec![
        "draft answer",
        "<suggestion>check it</suggestion><suggested_role>verifier</suggested_role>",
        "ACCEPT looks right",
    ]);
    let mut c = coord(router, worker);
    let res = c.run("q").unwrap();
    // turn 2's role must be Verifier (override), not Worker (head pick)
    assert_eq!(res.turns[2].role, Role::Verifier);
    assert_eq!(res.terminated_by, "verifier_accept");
}

#[test]
fn only_worker_turns_update_router_obs() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    // Worker (updates obs via <think>), Thinker (must NOT update), Worker again
    let router = ScriptedRouter::new(
        vec![(0, Role::Worker), (2, Role::Thinker), (0, Role::Worker)],
        seen.clone(),
    );
    let worker = ScriptedWorker::new(vec![
        "<think>first thought</think> answer one",
        "<suggestion>x</suggestion><suggested_role>solver</suggested_role>",
        "<think>second thought</think> answer two",
    ]);
    let mut c = coord(router, worker);
    c.max_turns = 4;
    c.suppress_cold_verifier = true;
    let _ = c.run("the question").unwrap();

    let obs = seen.borrow();
    // turn 0 obs is the bare query
    assert_eq!(obs[0], "the question");
    // turn 1 obs gained reference_thought_0 (from the Worker turn 0)
    assert!(obs[1].contains("<reference_thought_0>first thought</reference_thought_0>"));
    // turn 2 obs is UNCHANGED from turn 1 — the Thinker turn did not update obs
    assert_eq!(obs[1], obs[2]);
    // turn 3 obs gained reference_thought_1 (from the Worker turn 2)
    assert!(obs[3].contains("<reference_thought_1>second thought</reference_thought_1>"));
}

#[test]
fn parse_verification_only_matches_accept_prefix() {
    // "REJECT" must not terminate; only a leading ACCEPT does.
    let seen = Rc::new(RefCell::new(Vec::new()));
    let router = ScriptedRouter::new(vec![(0, Role::Worker), (1, Role::Verifier)], seen);
    let worker = ScriptedWorker::new(vec!["work", "REJECT not yet"]);
    let mut c = coord(router, worker);
    c.max_turns = 2;
    let res = c.run("q").unwrap();
    assert_eq!(res.terminated_by, "max_turns"); // REJECT did not accept
}

#[test]
fn empty_solver_reply_falls_through_on_accept() {
    // Python `last_response or reply`: a "" solver reply is falsy, so on ACCEPT
    // the verifier's own reply becomes the final answer.
    let seen = Rc::new(RefCell::new(Vec::new()));
    let router = ScriptedRouter::new(vec![(0, Role::Worker), (1, Role::Verifier)], seen);
    let worker = ScriptedWorker::new(vec!["", "ACCEPT done"]);
    let mut c = coord(router, worker);
    c.max_turns = 2;
    let res = c.run("q").unwrap();
    assert_eq!(res.terminated_by, "verifier_accept");
    assert_eq!(res.final_answer, "ACCEPT done"); // not ""
}

#[test]
fn full_loop_runs_with_real_mock_pool() {
    // smoke test against the actual MockWorker (verifier accepts on 2nd call)
    let seen = Rc::new(RefCell::new(Vec::new()));
    let router = ScriptedRouter::new(
        vec![
            (0, Role::Worker),
            (1, Role::Verifier),
            (0, Role::Worker),
            (1, Role::Verifier),
        ],
        seen,
    );
    let mut c = coord(router, MockWorker::new());
    c.max_turns = 5;
    let res = c.run("Implement binary search.").unwrap();
    assert_eq!(res.terminated_by, "verifier_accept");
}
