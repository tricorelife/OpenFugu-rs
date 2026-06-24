// OpenFugu — Apache-2.0. Phase 0 CLI: offline entry points that need no model
// weights, no API keys, no network — mirroring the offline modes of
// openfugu/ultra.py (--self-test) and openfugu/mini.py (--demo).
//
//   openfugu conductor-selftest        # parse + execute the canned DAG (ultra.py --self-test)
//   openfugu trinity-demo [query]      # run the step_trinity loop over the mock pool
//
// The real Qwen3 router (Phase 2) is not part of Phase 0; trinity-demo uses a
// transparent placeholder router so the coordination loop is demonstrable offline.

use std::process::ExitCode;

use fugu_conductor::{
    conductor_prompt, parse_workflow, run_ultra, summarize_step, visible_indices, CannedConductor,
    ConductorExecutor, PyVal, CANNED,
};
use fugu_coordinator::Coordinator;
use fugu_core::{Message, Role, RouteDecision, Router, DEFAULT_SLOT_LABELS};
use fugu_workers::{MockWorker, UltraMockWorker};

/// Phase 0 placeholder router: deterministically alternates Worker/Verifier so
/// the loop is demonstrable offline. NOT the trained Qwen3 router (that is Phase 2).
struct PlaceholderRouter {
    turn: usize,
}

impl Router for PlaceholderRouter {
    fn route(&mut self, _messages: &[Message], _sample: bool, _mask: Option<&[bool]>) -> Result<RouteDecision, String> {
        let role = if self.turn.is_multiple_of(2) {
            Role::Worker
        } else {
            Role::Verifier
        };
        self.turn += 1;
        Ok(RouteDecision {
            agent_id: 0,
            role_id: role.id(),
            role_name: role,
            agent_logits: vec![],
            role_logits: vec![],
        })
    }
}

fn labels() -> Vec<String> {
    DEFAULT_SLOT_LABELS.iter().map(|s| s.to_string()).collect()
}

fn conductor_selftest() -> ExitCode {
    let (mids, subs, acc) = parse_workflow(CANNED);
    println!("parsed workflow:");
    println!("  model_id   = {mids:?}");
    println!(
        "  subtasks   = {:?}",
        subs.iter().map(|s| s.as_str()).collect::<Vec<_>>()
    );
    println!("  access_list= {acc:?}");

    assert_eq!(mids, vec![PyVal::Int(2), PyVal::Int(0), PyVal::Int(1)]);
    assert_eq!(
        acc,
        vec![
            PyVal::List(vec![]),
            PyVal::List(vec![PyVal::Int(0)]),
            PyVal::List(vec![PyVal::Int(0), PyVal::Int(1)]),
        ]
    );
    assert_eq!(mids.len(), 3);
    assert_eq!(subs.len(), 3);
    assert_eq!(acc.len(), 3);

    assert_eq!(visible_indices(&acc, 0).unwrap(), Vec::<usize>::new());
    assert_eq!(visible_indices(&acc, 1).unwrap(), vec![0]);
    assert_eq!(visible_indices(&acc, 2).unwrap(), vec![0, 1]);
    // forward-ref rejection
    assert!(visible_indices(&[PyVal::List(vec![]), PyVal::List(vec![PyVal::Int(2)])], 1).is_err());

    let lbls = labels();
    let mut w = UltraMockWorker::new();
    let res = ConductorExecutor::new(&mut w, lbls.clone())
        .execute(&mids, &subs, &acc)
        .expect("canned workflow executes");
    for step in &res.steps {
        println!("{}", summarize_step(step, &lbls));
    }
    assert_eq!(res.steps.len(), 3);
    assert!(!res.final_answer.is_empty());
    println!("\nPASS — parser, equal-length, DAG order, forward-ref ban, execution all OK");
    ExitCode::SUCCESS
}

/// Offline Fugu-Ultra (Conductor) flow: build the conductor prompt, "conduct"
/// (a mock conductor emits the canned 3-list — a trained 7B / API model goes
/// here in production), parse the workflow, execute the DAG over the pool.
fn ultra_demo(query: &str) -> ExitCode {
    let labels = labels();
    println!("conductor: MockConductor (offline stand-in — a trained 7B / API model emits the DAG in production)");
    println!("query: {query}\n");

    let prompt = conductor_prompt(query, &labels);
    let preview: String = prompt[0].content.chars().take(80).collect();
    println!("conductor prompt[system] (first 80): {preview}…\n");

    // conduct -> parse -> execute, all via the real driver (offline conductor + pool)
    let mut conductor = CannedConductor::default();
    let mut pool = UltraMockWorker::new();
    let res = match run_ultra(&mut conductor, &mut pool, query, &labels, fugu_conductor::ConductorFormat::ThreeList) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ultra failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    for step in &res.steps {
        println!("{}", summarize_step(step, &labels));
    }
    let fin: String = res.final_answer.chars().take(400).collect();
    println!("\nfinal answer (step {} output):\n{fin}", res.steps.len() - 1);
    ExitCode::SUCCESS
}

fn trinity_demo(query: &str) -> ExitCode {
    println!("worker pool: MockWorker (offline)");
    println!("router: PlaceholderRouter (Phase 0 stand-in — real Qwen3 router is Phase 2)");
    println!("query: {query}\n");
    let mut c = Coordinator::new(PlaceholderRouter { turn: 0 }, MockWorker::new());
    c.sample = false;
    let res = match c.run(query) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("coordination failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    for turn in &res.turns {
        let reply: String = turn.reply.chars().take(80).collect();
        println!("  turn {}: agent={} role={}  {}", turn.turn, turn.agent_id, turn.role.as_str(), reply);
    }
    println!(
        "\nterminated_by: {}  ({} turns)",
        res.terminated_by,
        res.turns.len()
    );
    let fin: String = res.final_answer.chars().take(400).collect();
    println!("final: {fin}");
    ExitCode::SUCCESS
}

fn usage() -> ExitCode {
    eprintln!(
        "openfugu (Phase 0) — offline entry points\n\n\
         USAGE:\n  \
         openfugu conductor-selftest        parse + execute the canned Conductor DAG\n  \
         openfugu trinity-demo [query]      run the step_trinity loop over the mock pool\n  \
         openfugu ultra-demo [query]        Fugu-Ultra: conduct -> parse -> execute the workflow DAG"
    );
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("conductor-selftest") => conductor_selftest(),
        Some("trinity-demo") => {
            let q = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| "Implement binary search in Python and prove it terminates.".to_string());
            trinity_demo(&q)
        }
        Some("ultra-demo") => {
            let q = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| "Devise, implement, and verify a solution.".to_string());
            ultra_demo(&q)
        }
        _ => usage(),
    }
}
