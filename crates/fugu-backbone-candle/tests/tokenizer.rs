// Verify the Rust `tokenizers` crate reproduces HF AutoTokenizer's ids for the
// raw transcript (no torch needed). Reference (HF, no special tokens):
//   "user: What is 17 + 25? Answer briefly."
//   -> [872, 25, 3555, 374, 220, 16, 22, 488, 220, 17, 20, 30, 21806, 26753, 13]

use std::path::PathBuf;
use tokenizers::Tokenizer;

#[test]
fn tokenizer_matches_hf_reference() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/qwen3-0.6b/tokenizer.json");
    if !p.exists() {
        eprintln!("SKIP: {} not found", p.display());
        return;
    }
    let tok = Tokenizer::from_file(&p).unwrap();
    let text = "user: What is 17 + 25? Answer briefly.";
    let hf = [872u32, 25, 3555, 374, 220, 16, 22, 488, 220, 17, 20, 30, 21806, 26753, 13];

    for add_special in [true, false] {
        let enc = tok.encode(text, add_special).unwrap();
        eprintln!("add_special={add_special}: {:?}", enc.get_ids());
        assert_eq!(enc.get_ids(), &hf, "mismatch at add_special={add_special}");
    }
}
