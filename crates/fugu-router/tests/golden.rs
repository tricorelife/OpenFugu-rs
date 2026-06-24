// Golden parity for the Rust router against the proven Python reference.
//
// HONEST SCOPE: of the eventual 5 layers (transcript → token_ids → hidden →
// logits → argmax), this asserts only the LAST TWO today — given the reference's
// captured hidden state, the Rust head math must reproduce the reference logits
// and the argmax decision. The tokenizer and backbone-forward layers are
// CAPTURED in the golden but NOT yet asserted (they need the candle/tch backbone
// from Phase 2b). Hence the name `head_and_argmax_parity`, not "5-layer".
//
// GATED on artifacts/golden/router_golden.json (scripts/gen_router_golden.py,
// needs the checkpoint). Offline it skips — UNLESS FUGU_REQUIRE_GOLDEN=1 (set in
// CI once weights are wired), where a missing fixture is a hard failure so the
// real-weight parity can't be silently deferred forever.

use std::path::PathBuf;

use fugu_router::{argmax, route_logits, split_logits};

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/golden/router_golden.json")
}

#[test]
fn router_golden_head_and_argmax_parity() {
    let path = golden_path();
    if !path.exists() {
        let msg = format!(
            "golden fixture {} not found.\n  \
             Fetch the checkpoint (scripts/fetch_artifacts.py) then run\n  \
             FUGU_MODEL=.. FUGU_VECTOR=.. FUGU_FIXTURE=.. python scripts/gen_router_golden.py",
            path.display()
        );
        if std::env::var("FUGU_REQUIRE_GOLDEN").as_deref() == Ok("1") {
            panic!("FUGU_REQUIRE_GOLDEN=1 but {msg}");
        }
        eprintln!("SKIP golden parity: {msg}");
        return;
    }

    let raw = std::fs::read_to_string(&path).expect("read golden");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("parse golden");

    let head: Vec<f32> = v["head"]
        .as_array()
        .expect("head array")
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();

    let cases = v["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "golden has no cases");

    let mut checked = 0;
    for (i, c) in cases.iter().enumerate() {
        let hidden: Vec<f32> = c["hidden"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let want_logits: Vec<f32> = c["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let want_agent = c["agent_id"].as_u64().unwrap() as usize;
        let want_role = c["role_id"].as_u64().unwrap() as usize;

        // LAYER: head logits — Rust head @ reference hidden must match reference logits
        let got = route_logits(&head, &hidden);
        for (j, (&g, &w)) in got.iter().zip(&want_logits).enumerate() {
            assert!(
                (g - w).abs() < 1e-2,
                "case {i} logit {j}: got {g} want {w}"
            );
        }

        // LAYER: argmax routing decision must match exactly
        let (agent, role) = split_logits(&got);
        assert_eq!(argmax(&agent), want_agent, "case {i} agent_id");
        assert_eq!(argmax(&role), want_role, "case {i} role_id");
        checked += 1;
    }
    eprintln!("golden parity OK on {checked} cases (head + argmax layers)");
}
