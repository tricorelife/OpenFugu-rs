# FuguFork

FuguFork is a Rust reimplementation of
[OpenFugu](https://github.com/trotsky1997/OpenFugu), an open reconstruction of
Sakana AI's Fugu model orchestrator. It exposes one OpenAI-compatible model
while a small TRINITY router chooses a worker model and one of three roles
(`Worker`, `Thinker`, or `Verifier`) at every coordination step.

The repository contains two execution paths:

- **Fugu / TRINITY:** per-step model-and-role routing, optional k-of-n agent
  masks, role-specific prompts, reference-thought propagation, and
  `ACCEPT`/`REJECT` verification.
- **Fugu-Ultra:** a Conductor plans a bounded workflow DAG as three lists, then
  workers execute it in dependency order with explicit predecessor visibility.

> This is an independent implementation and is not affiliated with Sakana AI.
> Model weights are not redistributed; `fugufork fetch` downloads them from
> their original sources and verifies pinned SHA-256 digests.

## Current status

| Area | Status |
|---|---|
| Router backbone | Real Qwen3-0.6B inference with Candle on CPU/F32; deterministic mock and remote-inference fallbacks also exist |
| Published adaptation | Real OpenFugu adapted matrices plus the published 7-worker/3-role head |
| Coordinator | Per-step routing is the default; the earlier classic loop remains an explicit compatibility mode |
| Worker backends | OpenAI-compatible HTTP providers, local Hugging Face Qwen3 directories, and an in-process development mock |
| Fugu-Ultra | Upstream three-list DSL, validation, dependency ordering, visibility injection, heuristic or model-backed planning |
| Head replacement | Upstream-compatible one-dimensional `.npy` head replacement; JSON arrays are also accepted |
| Training primitives | Tested sep-CMA-ES optimizer with ask/tell support; the upstream Conductor GRPO training stack is not ported |

### Router parity check

The real Candle path was run against the published 37-case fixture using the
artifacts fetched by this project:

| Router | Agent accuracy | Role accuracy |
|---|---:|---:|
| Adapted OpenFugu matrices | 37/37 (100%) | 37/37 (100%) |
| Base Qwen3 (`--no-svf`) | 35/37 (94.6%) | 37/37 (100%) |

These numbers validate routing parity for the pinned fixture; they are not a
benchmark of downstream worker answer quality.

## How it works

```text
messages
   │
   ├─ raw "role: content" transcript
   │       │
   │       └─ Qwen3-0.6B Candle backbone → penultimate-token hidden state
   │                    │
   │                    └─ split linear head → worker + role distributions
   │                                      │
   │                         optional agent_mask; sample each per-step turn
   │                                      │
   └─────────────────────────────── WorkerPool
                                          │
                           Worker / Thinker / Verifier
                                          │
                          ACCEPT, REJECT, or max-turn stop
```

The router does not answer the user. It only selects the worker slot and role.
Worker slot order matters: the published head scores seven ordered slots, and
the configured or local worker pool is mapped onto those slots in order.

Fugu-Ultra uses a separate plan-then-execute path. A workflow has three aligned
lists:

```text
model_id:   [0, 1, 2]
subtasks:   ["draft", "critique", "synthesize"]
access_list:[[], [0], "all"]
```

`access_list[i]` may only reference earlier steps. `"all"` means all earlier
steps. The parser accepts the upstream Python-list form as well as JSON and the
legacy tagged form, and caps authored workflows at five steps.

## Build and verify

Use a current stable Rust toolchain. The real local router and local workers are
CPU/F32 Candle paths, so allow several GiB of memory for model loading.

```bash
cd /Users/harryma/Documents/codes/ZH/idiot/tricorekernel/fugufork

cargo build --release

# Download Qwen3, the adapted matrices, head, and parity fixture.
# Existing files are reused only after SHA-256 verification.
cargo run --release -- fetch --output artifacts

# Real adapted-router verification.
cargo run --release -- verify --artifacts artifacts

# Useful control: base Qwen3 without adapted matrices.
cargo run --release -- verify --artifacts artifacts --no-svf
```

If the Qwen3 backbone is already present under the target artifact directory,
`fetch --skip-backbone` downloads only the OpenFugu adaptation, head, and
fixture.

## Configuration

[`config/default.toml`](config/default.toml) is intentionally runnable without
weights or credentials: with the real-router paths commented and no workers
configured, it uses deterministic in-process development mocks. For real
routing after `fetch`, enable these settings together:

```toml
[router]
model_dir = "artifacts/qwen3-0.6b"
head_path = "artifacts/router_head.safetensors"
adapted_weights_path = "artifacts/checkpoints"
apply_svf = true
max_sequence_length = 2048
hidden_dim = 1024
num_workers = 7
num_roles = 3
max_turns = 5
```

`model_dir` must contain `config.json`, `tokenizer.json`, and
`model.safetensors`. An explicitly configured `head_path` is loaded strictly;
invalid dtype, shape, or layout is an error. `model_path` is retained only for
compatibility with the earlier Rust prototype.

### Worker choices

Choose one worker backend for a run.

**Local Qwen3 workers** require no provider credentials:

```bash
cargo run --release -- serve \
  --config config/default.toml \
  --local-models "/models/Qwen3-0.6B,/models/Qwen3-1.7B" \
  --local-max-concurrent 1 \
  --require-workers
```

The comma-separated values are Hugging Face-style local Qwen3 directories.
The router's N slots reuse them as `slot_index % model_count`; repeated slots
share one loaded model and one concurrency limiter. Local generation uses
deterministic greedy decoding on CPU/F32, caps context with
`router.max_sequence_length`, and bounds requested output by the remaining
context. `--local-models` cannot be combined with `[[workers.pool]]`.

**HTTP workers** are declared as ordered `[[workers.pool]]` entries. The number
of entries must equal `router.num_workers`. Prefer an environment variable over
embedding a credential in TOML:

```toml
[[workers.pool]]
id = "slot-0-openai"
name = "OpenAI worker"
provider = "openai"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"
```

Built-in endpoint defaults cover OpenAI, Anthropic, Gemini's OpenAI-compatible
endpoint, Mistral, Together, Groq, DeepSeek, and OpenRouter. Set `api_url` for
another OpenAI-compatible server. `workers.timeout_secs` applies to outbound
requests and `workers.max_concurrent` limits each configured worker. Additional
`options` are merged into the provider request except for reserved request
fields.

If neither backend is selected, the CLI creates an in-process mock pool for
tests and local plumbing checks. Use `--require-workers` to reject that fallback
in production.

### Head-only replacement

Upstream `--head` semantics replace the loaded router head; they do not add a
delta to it:

```bash
cargo run --release -- serve \
  --config config/default.toml \
  --head /path/to/trained_head.npy
```

The upstream `.npy` vector is one-dimensional, finite, and has
`(num_workers + num_roles) * hidden_dim` entries for the published split head
(10,240 values at the default dimensions). A JSON array of numbers is accepted
as a convenience.

## CLI

```bash
# Inspect every command and its final set of options.
cargo run --release -- --help
cargo run --release -- serve --help

# Start the OpenAI-compatible service. Host/port override TOML only when set.
cargo run --release -- serve --config config/default.toml --port 8000

# Deterministic single routing decision (useful for diagnostics).
cargo run --release -- route \
  --config config/default.toml \
  --message "What is the capital of France?"

# Ultra with its dependency-free solve → critique → synthesize planner.
cargo run --release -- ultra \
  --config config/default.toml \
  --message "Explain, critique, and improve bubble sort."

# Ultra can use the same local-worker CSV; set conductor.dag_model to a
# worker slot ID (for example worker_0) to use a model-backed DAG planner.
cargo run --release -- ultra \
  --config config/default.toml \
  --local-models "/models/Qwen3-0.6B" \
  --message "Compare two implementation strategies."

# Print resolved configuration; literal worker API keys are redacted.
cargo run --release -- config --config config/default.toml
```

## HTTP API

The service exposes:

- `GET /health` (always public)
- `GET /v1/models`
- `POST /v1/chat/completions`

The `/v1` routes require `Authorization: Bearer ...` when an inbound token is
configured. `server.api_key_env` names the environment variable to read; if it
is omitted, a present `FUGUFORK_API_KEY` is used automatically.

```bash
export FUGUFORK_API_KEY='change-me'

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $FUGUFORK_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "fugufork",
    "messages": [{"role": "user", "content": "Solve this carefully."}],
    "agent_mask": [true, true, false, true, false, true, true],
    "max_tokens": 512
  }'
```

Per-step coordination is the default when `coordinator` is omitted. Set
`"coordinator": "classic"` (also `legacy` or `orchestrate`) only to select the
earlier compatibility loop. `agent_mask` is a non-standard extension: it must
contain exactly one boolean per router worker, with at least one `true` value.
Standard generation controls such as `temperature`, `top_p`, `stop`,
`max_tokens`, and `tools` are forwarded to HTTP workers.

Server-level `timeout_secs` bounds a complete orchestration request and
`max_inflight` bounds concurrent orchestrations; saturation returns HTTP 429.
By default the server binds to loopback. CORS is permissive when
`enable_cors = true`, so review both binding and authentication before exposing
the service.

## Quality gates

Run all gates before shipping a change:

```bash
cargo fmt --all -- --check
cargo test --all-targets
cargo test --doc
cargo clippy --all-targets -- -D warnings
cargo build --release
```

No fixed test count is documented because it changes as coverage grows. Tests
cover router math and masks, real-artifact parsing, Candle shape regressions,
coordinator behavior, Ultra parsing/DAG execution, worker HTTP and local paths,
server validation/authentication, artifact integrity, and sep-CMA-ES.

## Honest boundaries

- Live provider end-to-end tests require the user's provider credentials and
  network access. Unit/integration tests use mocks and do not prove that every
  provider account, model name, or quota is currently valid.
- `stream: true` returns OpenAI-shaped SSE chunks, but orchestration and
  verification finish first; the completed answer is then replayed in chunks.
  This is not worker-to-client token streaming.
- The local Qwen3 worker is a deterministic CPU/F32 greedy generator. It is a
  real inference path, but it is not a high-throughput GPU serving engine and
  does not implement sampling controls such as temperature or top-p.
- The sep-CMA-ES optimizer is implemented, including an asynchronous-friendly
  ask/tell API. Upstream Conductor GRPO/TRL training has not been ported to
  Rust and still requires a separate training stack and suitable compute.
- The in-process mock router/worker path exists for development only. Configure
  the real artifacts and a real worker backend before evaluating answer quality.

## License

Apache-2.0, matching the upstream repository. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
