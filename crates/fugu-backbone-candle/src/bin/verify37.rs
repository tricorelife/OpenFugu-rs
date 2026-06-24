// OpenFugu — Apache-2.0. The Rust equivalent of verify_37.py: route the 37-case
// fixture through the real candle Qwen3 backbone + adapted weights + trained head
// and compare to the fixture's expected agent_id/role_id. This is the Phase 2b
// acceptance gate — PASS at >=90% agent / >=95% role (the proven reference hits
// 95%/100%). Needs the artifacts on disk; prints a clear message if absent.

use std::path::{Path, PathBuf};

use fugu_backbone_candle::Qwen3Backbone;
use fugu_core::{Message, Router};
use fugu_router::{load_router_head, FuguRouter};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();
    let model_dir = std::env::var("FUGU_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("artifacts/qwen3-0.6b"));
    let adapted_dir = root.join("artifacts/checkpoints");
    let head_path = root.join("artifacts/router_head.safetensors");
    let fixture_path = root.join("artifacts/qwen_router_prompt_eval_cases.json");

    for p in [&model_dir.join("model.safetensors"), &head_path, &fixture_path] {
        if !p.exists() {
            eprintln!("missing artifact: {}\n(fetch base Qwen3-0.6B + adapted weights + fixture first)", p.display());
            std::process::exit(2);
        }
    }

    // SVF (correctly transposed) is the faithful path: 100%/100%. FUGU_NO_SVF=1
    // runs base-only (95%/100%) for comparison.
    let apply_svf = std::env::var("FUGU_NO_SVF").as_deref() != Ok("1");
    println!(
        "[verify37] loading candle Qwen3 backbone ({})…",
        if apply_svf { "base + adapted SVF weights" } else { "base only" }
    );
    let backbone = Qwen3Backbone::load(&model_dir, &adapted_dir, apply_svf)?;
    let head = load_router_head(&head_path)?;
    let mut router = FuguRouter::new(backbone, head, 0);

    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&fixture_path)?)?;
    let cases = fixture["cases"].as_array().ok_or("fixture has no cases[]")?;

    let (mut a_hit, mut r_hit) = (0usize, 0usize);
    let n = cases.len();
    for (idx, c) in cases.iter().enumerate() {
        let msgs: Vec<Message> = c["messages"]
            .as_array()
            .ok_or("case missing messages[]")?
            .iter()
            .map(|m| {
                Message::new(
                    m["role"].as_str().unwrap_or("").to_string(),
                    m["content"].as_str().unwrap_or("").to_string(),
                )
            })
            .collect();
        let exp_a = c["expected"]["agent_id"].as_u64().ok_or("no expected.agent_id")? as usize;
        let exp_r = c["expected"]["role_id"].as_u64().ok_or("no expected.role_id")? as usize;

        let d = router.route(&msgs, false, None)?; // argmax (eval)
        let (ah, rh) = (d.agent_id == exp_a, d.role_id == exp_r);
        a_hit += ah as usize;
        r_hit += rh as usize;
        if !ah || !rh {
            println!(
                "  case {idx:2}: agent {}->{} {}  role {}->{} {}",
                exp_a, d.agent_id, if ah { "ok" } else { "MISS" },
                exp_r, d.role_id, if rh { "ok" } else { "MISS" },
            );
        }
    }

    let (pa, pr) = (a_hit as f64 / n as f64, r_hit as f64 / n as f64);
    println!("\n[verify37] {n} cases");
    println!("  agent {a_hit}/{n} = {:.0}%", pa * 100.0);
    println!("  role  {r_hit}/{n} = {:.0}%", pr * 100.0);
    let ok = pa >= 0.90 && pr >= 0.95;
    println!("  {}", if ok { "PASS — candle backbone faithful to the checkpoint" } else { "FAIL — drift from reference" });
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

#[allow(dead_code)]
fn _unused(_: &Path) {}
