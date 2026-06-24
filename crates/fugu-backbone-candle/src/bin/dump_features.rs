// OpenFugu — Apache-2.0. Dump the candle Qwen3 router's penultimate hidden state
// for each benchmark question, so a calibrated routing head can be trained on
// (hidden -> best worker) pairs. The ONLY step that needs candle; labeling +
// training + eval happen in scripts/route_experiment.py.
//
//   dump-features --model <qwen3 dir> --questions bench/questions.json --out features.json

use std::path::PathBuf;

use fugu_backbone_candle::Qwen3Backbone;
use fugu_core::{router_system_prompt, Message, N_AGENTS};
use fugu_router::{format_transcript, Backbone};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_dir = PathBuf::from(arg(&args, "--model").ok_or("need --model")?);
    let q_path = arg(&args, "--questions").ok_or("need --questions")?;
    let out_path = arg(&args, "--out").unwrap_or_else(|| "features.json".into());

    let adapted = model_dir.join("../checkpoints");
    let head = fugu_router::load_router_head(&model_dir.join("../router_head.safetensors"))?;
    let _ = head; // head not needed for hidden dump; loaded only to validate presence
    eprintln!("[dump] loading candle Qwen3 backbone …");
    let backbone = Qwen3Backbone::load(&model_dir, &adapted, true)?;
    let sys = router_system_prompt(N_AGENTS);

    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&q_path)?)?;
    let questions = doc["questions"].as_array().ok_or("questions[] missing")?;

    let mut out = Vec::new();
    for (i, q) in questions.iter().enumerate() {
        let id = q["id"].as_str().unwrap_or("");
        let domain = q["domain"].as_str().unwrap_or("");
        let text_q = q["q"].as_str().unwrap_or("");
        // condition exactly as the router would: [router_system, user question]
        let msgs = [Message::system(sys.clone()), Message::user(text_q)];
        let hidden = backbone.penultimate_hidden(&format_transcript(&msgs))?;
        out.push(serde_json::json!({"id": id, "domain": domain, "hidden": hidden}));
        if (i + 1) % 6 == 0 {
            eprintln!("[dump] {}/{}", i + 1, questions.len());
        }
    }
    std::fs::write(&out_path, serde_json::to_vec(&out)?)?;
    eprintln!("[dump] wrote {} feature rows -> {out_path}", out.len());
    Ok(())
}
