// OpenFugu — Apache-2.0. Per-step TRINITY coordination loop, faithful to
// step_trinity in openfugu/mini.py.
//
// Each turn: the router conditions on a SINGLE evolving user message (the
// question + accumulated solver thoughts), routes to (agent_id, role), the
// role-specific worker is dispatched, and the loop terminates on a verifier
// ACCEPT or max_turns. Several behaviours are load-bearing and easy to get
// wrong — they are pinned by the tests in tests/coordinator.rs:
//   * only the SOLVER (Worker) updates the router observation, via
//     <reference_thought_N>; Thinker/Verifier do not.
//   * a Thinker's <suggested_role> OVERRIDES the head's role pick next turn.
//   * a Verifier picked before any solver response is, by default, re-routed to
//     Worker (suppress_cold_verifier) — a deliberate deviation; disable it to
//     reproduce raw step_trinity (terminate with no response).
//
// The loop is exposed two ways: `run_coordination` borrows a `&mut dyn Router` +
// `&mut dyn Worker` (so a server can build fresh instances per request and run
// them concurrently), and the owning `Coordinator<R, W>` wrapper preserves the
// Phase 0 ergonomics/tests.

use std::time::Instant;

use fugu_core::{
    router_system_prompt, Message, Role, Router, RunResult, Turn, Worker, MAX_TURNS, N_AGENTS,
    RUN_DEADLINE_MSG, SYSTEM_PROMPT, THINKER_PROMPT, VERIFICATION_PROMPT,
};
use regex::Regex;

/// Knobs for one coordination run (the non-model half of the old Coordinator).
#[derive(Clone, Debug)]
pub struct CoordConfig {
    pub max_turns: usize,
    pub stop_token: String,
    pub sample: bool,
    pub suppress_cold_verifier: bool,
    pub agent_mask: Option<Vec<bool>>,
    /// Hard wall-clock deadline for the whole run. Checked before each turn so the
    /// blocking task self-terminates near the server's timeout instead of
    /// orphaning (and pinning its concurrency permit) past it. `None` = no cap.
    pub deadline: Option<Instant>,
}

impl Default for CoordConfig {
    fn default() -> Self {
        CoordConfig {
            max_turns: MAX_TURNS,
            stop_token: "ACCEPT".to_string(),
            sample: true,
            suppress_cold_verifier: true,
            agent_mask: None,
            deadline: None,
        }
    }
}

/// The step_trinity loop, operating on borrowed router/worker so callers need
/// not own them.
pub fn run_coordination(
    router: &mut dyn Router,
    worker: &mut dyn Worker,
    cfg: &CoordConfig,
    query: &str,
) -> Result<RunResult, String> {
    let mut obs = query.to_string(); // the evolving router observation (messages[1].content)
    let mut ref_id = 0usize; // <reference_thought_N> counter
    let mut res = RunResult::default();
    let mut last_response: Option<String> = None; // full latest solver output
    let mut suggestion: Option<String> = None; // thinker's <suggestion> for next worker
    let mut suggested_role: Option<Role> = None; // thinker's <suggested_role> override

    let sys = router_system_prompt(N_AGENTS);
    let mask = cfg.agent_mask.as_deref();

    for t in 0..cfg.max_turns {
        // honor the wall-clock deadline BEFORE starting another router/worker call,
        // so an orphaned blocking task stops instead of running to max_turns.
        if let Some(d) = cfg.deadline {
            if Instant::now() >= d {
                return Err(RUN_DEADLINE_MSG.to_string());
            }
        }
        let route_msgs = [Message::system(sys.clone()), Message::user(obs.clone())];
        let r = router
            .route(&route_msgs, cfg.sample, mask)
            .map_err(|e| format!("router failed at turn {t}: {e}"))?;

        // thinker override consumes here
        let mut role = suggested_role.take().unwrap_or(r.role_name);
        let agent_id = r.agent_id;

        if role == Role::Verifier && last_response.is_none() {
            if cfg.suppress_cold_verifier {
                role = Role::Worker; // no-op verifier -> work instead
            } else {
                res.terminated_by = "verifier_no_response".to_string();
                break;
            }
        }

        let msgs = format_messages(role, query, last_response.as_deref(), suggestion.as_deref());
        let reply = worker
            .call(role.as_str(), &msgs, agent_id)
            .map_err(|e| format!("worker failed at turn {t}: {e}"))?;
        res.turns.push(Turn {
            turn: t,
            agent_id,
            role,
            reply: reply.clone(),
        });

        match role {
            Role::Worker => {
                last_response = Some(reply.clone());
                suggestion = None;
                // only the SOLVER updates the router obs, via <reference_thought_N>
                let thought = extract_thought(&reply);
                if !thought.is_empty() {
                    obs.push_str(&format!(
                        "\n<reference_thought_{ref_id}>{thought}</reference_thought_{ref_id}>"
                    ));
                    ref_id += 1;
                }
            }
            Role::Thinker => {
                let (sr, sug) = parse_thinker(&reply);
                suggested_role = sr;
                suggestion = sug;
            }
            Role::Verifier => {
                suggestion = None;
                if parse_verification(&reply, &cfg.stop_token) {
                    // Python `last_response or reply`: an empty solver string is falsy
                    res.final_answer = py_or(last_response.clone(), reply);
                    res.terminated_by = "verifier_accept".to_string();
                    return Ok(res);
                }
            }
        }
    }

    // Python `last_response or (turns[-1].reply if turns else "")`: empty
    // last_response falls through to the latest turn's reply.
    res.final_answer = py_or(
        last_response,
        res.turns.last().map(|t| t.reply.clone()).unwrap_or_default(),
    );
    if res.terminated_by.is_empty() {
        res.terminated_by = "max_turns".to_string();
    }
    Ok(res)
}

/// Owning convenience wrapper (Phase 0 API; delegates to [`run_coordination`]).
pub struct Coordinator<R: Router, W: Worker> {
    pub router: R,
    pub worker: W,
    pub max_turns: usize,
    pub stop_token: String,
    pub sample: bool,
    pub suppress_cold_verifier: bool,
    pub agent_mask: Option<Vec<bool>>,
}

impl<R: Router, W: Worker> Coordinator<R, W> {
    pub fn new(router: R, worker: W) -> Self {
        Coordinator {
            router,
            worker,
            max_turns: MAX_TURNS,
            stop_token: "ACCEPT".to_string(),
            sample: true,
            suppress_cold_verifier: true,
            agent_mask: None,
        }
    }

    fn config(&self) -> CoordConfig {
        CoordConfig {
            max_turns: self.max_turns,
            stop_token: self.stop_token.clone(),
            sample: self.sample,
            suppress_cold_verifier: self.suppress_cold_verifier,
            agent_mask: self.agent_mask.clone(),
            deadline: None,
        }
    }

    pub fn run(&mut self, query: &str) -> Result<RunResult, String> {
        let cfg = self.config();
        run_coordination(&mut self.router, &mut self.worker, &cfg, query)
    }
}

/// Role-specific worker messages, faithful to core.py's _format_agent/thinker/
/// verifier_messages.
pub fn format_messages(
    role: Role,
    query: &str,
    last_response: Option<&str>,
    suggestion: Option<&str>,
) -> Vec<Message> {
    let sys = Message::system(SYSTEM_PROMPT);
    match role {
        Role::Thinker => {
            let mut info = query.to_string();
            // Python `if last_response:` — an empty solver string is falsy, skip it
            if let Some(lr) = last_response.filter(|s| !s.is_empty()) {
                info.push_str(&format!("\n\nCurrent response:\n{lr}"));
            }
            vec![sys, Message::user(format_kv(THINKER_PROMPT, &[("info", &info)]))]
        }
        Role::Verifier => {
            let mut vp = format_kv(
                VERIFICATION_PROMPT,
                &[("query", query), ("response", last_response.unwrap_or(""))],
            );
            if let Some(s) = suggestion {
                vp.push_str(&format!(
                    "These are useful suggestions when drafting your response:\n\
                     <suggestion>{s}</suggestion>"
                ));
            }
            vec![sys, Message::user(vp)]
        }
        Role::Worker => {
            let mut content = query.to_string();
            if let Some(s) = suggestion {
                content.push_str(&format!(
                    "when drafting your response, thinking of following:\n\
                     <suggestion>{s}</suggestion>"
                ));
            }
            vec![sys, Message::user(content)]
        }
    }
}

/// Mirror `_parse_verification_response`: ACCEPT (vs REJECT) at the start.
pub fn parse_verification(text: &str, stop_token: &str) -> bool {
    text.trim().to_uppercase().starts_with(stop_token)
}

/// Python `primary or fallback` for strings: an empty string is falsy and falls
/// through to `fallback`.
fn py_or(primary: Option<String>, fallback: String) -> String {
    match primary {
        Some(s) if !s.is_empty() => s,
        _ => fallback,
    }
}

/// Single-pass `{key}` substitution, like Python `str.format(**kv)`: substituted
/// values are NOT re-scanned, so a query containing a literal `{response}` is
/// left intact (a naive chained `.replace` would corrupt it).
fn format_kv(template: &str, kv: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(close) = template[i + 1..].find('}') {
                let key = &template[i + 1..i + 1 + close];
                if let Some((_, val)) = kv.iter().find(|(k, _)| *k == key) {
                    out.push_str(val);
                    i = i + 1 + close + 1;
                    continue;
                }
            }
        }
        // copy one char (UTF-8 safe via char boundary)
        let ch = template[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Mirror `_get_obs`: take the `<think>...</think>` content; if absent, the
/// whole reply (minus stray think tags).
pub fn extract_thought(reply: &str) -> String {
    let re = Regex::new(r"(?is)<think>(.*?)</think>").unwrap();
    if let Some(c) = re.captures(reply) {
        return c.get(1).unwrap().as_str().trim().to_string();
    }
    reply.replace("<think>", "").replace("</think>", "").trim().to_string()
}

/// Mirror `_parse_thinker_response`: extract `<suggested_role>` + `<suggestion>`.
pub fn parse_thinker(text: &str) -> (Option<Role>, Option<String>) {
    let role_re =
        Regex::new(r"(?i)<suggested_role>\s*(solver|thinker|verifier)\s*</suggested_role>").unwrap();
    let role = role_re
        .captures(text)
        .and_then(|c| Role::from_suggested(c.get(1).unwrap().as_str()));

    let sug_re = Regex::new(r"(?is)<suggestion>\s*(.*?)\s*</suggestion>").unwrap();
    let sug = sug_re.captures(text).and_then(|c| {
        let s = c.get(1).unwrap().as_str().trim();
        if s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    });
    (role, sug)
}

#[cfg(test)]
mod unit {
    use super::*;

    // routers/workers that MUST NOT be touched once the deadline has passed
    struct PanicRouter;
    impl Router for PanicRouter {
        fn route(&mut self, _: &[Message], _: bool, _: Option<&[bool]>) -> Result<fugu_core::RouteDecision, String> {
            panic!("router dispatched after the deadline");
        }
    }
    struct PanicWorker;
    impl Worker for PanicWorker {
        fn call(&mut self, _: &str, _: &[Message], _: usize) -> Result<String, String> {
            panic!("worker dispatched after the deadline");
        }
    }

    #[test]
    fn past_deadline_stops_before_any_dispatch() {
        let cfg = CoordConfig {
            deadline: Some(Instant::now() - std::time::Duration::from_secs(1)),
            ..Default::default()
        };
        let err = run_coordination(&mut PanicRouter, &mut PanicWorker, &cfg, "q").unwrap_err();
        assert_eq!(err, RUN_DEADLINE_MSG);
    }

    #[test]
    fn extract_thought_with_and_without_tags() {
        assert_eq!(extract_thought("<think>  the plan </think>rest"), "the plan");
        assert_eq!(extract_thought("no tags here"), "no tags here");
    }

    #[test]
    fn parse_thinker_extracts_role_and_suggestion() {
        let (role, sug) = parse_thinker(
            "<suggestion>do X</suggestion>\n<suggested_role>verifier</suggested_role>",
        );
        assert_eq!(role, Some(Role::Verifier));
        assert_eq!(sug.as_deref(), Some("do X"));
    }

    #[test]
    fn format_kv_does_not_resubstitute() {
        // a value containing a literal {response} must survive intact
        let out = format_kv("<q>{query}</q>", &[("query", "has {response} inside"), ("response", "X")]);
        assert_eq!(out, "<q>has {response} inside</q>");
    }
}
