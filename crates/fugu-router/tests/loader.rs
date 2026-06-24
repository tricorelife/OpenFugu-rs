// Loads the REAL published router head (artifacts/router_head.safetensors,
// sha256 7ff2db0e…) and checks the Rust safetensors loader produces a usable
// 10240-float head. Gated on the artifact (skips offline), hard-fails under
// FUGU_REQUIRE_GOLDEN=1.

use std::path::PathBuf;

use fugu_core::{HEAD_LEN, HEAD_ROWS, HIDDEN};
use fugu_router::{load_router_head, route_logits};

fn head_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/router_head.safetensors")
}

#[test]
fn loads_real_router_head() {
    let path = head_path();
    if !path.exists() {
        let msg = format!("{} not found (fetch from the HF dataset)", path.display());
        if std::env::var("FUGU_REQUIRE_GOLDEN").as_deref() == Ok("1") {
            panic!("FUGU_REQUIRE_GOLDEN=1 but {msg}");
        }
        eprintln!("SKIP head loader: {msg}");
        return;
    }

    let head = load_router_head(&path).expect("load real head");
    assert_eq!(head.len(), HEAD_LEN, "head must be {HEAD_LEN} floats");
    assert!(head.iter().all(|x| x.is_finite()), "head has non-finite values");
    // not all-zero (a real trained head)
    assert!(head.iter().any(|&x| x != 0.0), "head is all zeros");

    // it drives the head math: zero hidden -> zero logits, of the right arity
    let logits = route_logits(&head, &vec![0.0f32; HIDDEN]);
    assert_eq!(logits.len(), HEAD_ROWS);
    assert!(logits.iter().all(|&x| x == 0.0));
    eprintln!("loaded real router head: {HEAD_LEN} f32, finite, nonzero");
}

fn query_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/checkpoints/0002_query.kernel.safetensors")
}

#[test]
fn loads_real_adapted_matrix_with_transpose() {
    use fugu_router::load_adapted_matrix;
    let path = query_path();
    if !path.exists() {
        let msg = format!("{} not found (fetch the adapted query checkpoint)", path.display());
        if std::env::var("FUGU_REQUIRE_GOLDEN").as_deref() == Ok("1") {
            panic!("FUGU_REQUIRE_GOLDEN=1 but {msg}");
        }
        eprintln!("SKIP adapted-matrix loader: {msg}");
        return;
    }
    let key = "decoder.blocks.26.self_attention.query.kernel";
    // torch q_proj.weight is [2048, 1024]; the file stores Nx [1024, 2048]
    let m = load_adapted_matrix(&path, key, 2048, 1024, true).expect("load adapted query");
    assert_eq!((m.rows, m.cols), (2048, 1024));
    assert_eq!(m.data.len(), 2048 * 1024);
    assert!(m.data.iter().all(|x| x.is_finite()), "adapted matrix has non-finite");
    assert!(m.data.iter().any(|&x| x != 0.0), "adapted matrix all zeros");

    // verify the transpose against the raw file: torch[o][i] must equal file[i][o]
    let bytes = std::fs::read(&path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let t = st.tensor(key).unwrap();
    let raw: Vec<f32> = t
        .data()
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect(); // file layout [1024, 2048] row-major
    let fc = 2048usize;
    for &(o, i) in &[(0usize, 0usize), (5, 3), (2047, 1023), (1000, 500)] {
        assert_eq!(m.data[o * 1024 + i], raw[i * fc + o], "transpose mismatch at ({o},{i})");
    }
    eprintln!("loaded real adapted query matrix: torch [2048,1024], bf16->f32, transpose verified");
}

#[test]
fn square_kv_matrix_is_actually_transposed() {
    // regression for the shape-inference bug: square [1024,1024] k/v must STILL
    // be transposed (Wᵀ != W), not passed through.
    use fugu_router::load_adapted_matrix;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/checkpoints/key.safetensors");
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let key = "decoder.blocks.26.self_attention.key.kernel";
    let m = load_adapted_matrix(&path, key, 1024, 1024, true).expect("load adapted key");
    assert_eq!((m.rows, m.cols), (1024, 1024));

    let bytes = std::fs::read(&path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let raw: Vec<f32> = st
        .tensor(key)
        .unwrap()
        .data()
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect(); // file [1024,1024] row-major
    // transposed: torch[o][i] == file[i][o]; pick an asymmetric pair to prove it
    let (o, i) = (3usize, 7usize);
    assert_eq!(m.data[o * 1024 + i], raw[i * 1024 + o]);
    // and it must NOT equal the pass-through value (unless coincidentally symmetric)
    assert_ne!(
        m.data[o * 1024 + i], raw[o * 1024 + i],
        "square matrix was NOT transposed (the shape-inference bug)"
    );
    eprintln!("square k_proj transpose verified (torch[o][i]==file[i][o])");
}
