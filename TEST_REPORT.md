# OpenFugu (Rust 重写) — 测试报告

> 项目：用 Rust 重写 Sakana **Fugu**（"一个模型指挥一群大模型"）的两条产品线
> ——TRINITY 路由（Qwen3-0.6B 路由器 + ~10K 参数头）与 Conductor（发射 workflow DAG）。
> 本报告记录功能正确性、真实大模型端到端、以及"编排能否打过最强单模型"的有效性验证。

- 报告日期：2026-06-24
- 被测版本：`main` @ `7ad7ccf`（Fugu-Ultra: local Conductor + local pool end-to-end）
- 工具链：`cargo 1.96.0`（rustc 2026-05-25），macOS (darwin 24.6.0)，Apple Silicon (M4, 36G)
- 测试者：自动化测试 + 多轮对抗式审核（Codex review × 7 + 自审 × 1）

---

## 1. 结论速览

| 维度 | 结果 |
|---|---|
| 单元 / 集成测试 | **99 / 99 通过**（0 失败，0 忽略；含生产加固新增 10 项） |
| 静态检查 | `cargo clippy --workspace --all-targets` **零告警** |
| 路由功能复现 | 37 例 fixture **100% / 100%**（top-1 / top-3），优于原文档记录的 95% |
| 真实大模型端到端 | DeepSeek / 通义 / GLM 真实池打通，路由器派活 → worker 作答 → 池子隐藏 |
| Conductor / Fugu-Ultra | 本地 Conductor 发 DAG → 本地池执行，端到端跑通 |
| 有效性（编排 vs 最强单模型） | **打平**最强单模型（不劣化），相对随机 **+28 分**（靠规避弱 worker） |
| GPQA-Diamond 试点 | headroom **+0.000**：单模型 qwen-3-7-max 主导，路由只能打平 |
| 安全 | API key 不入 argv / 不打印 / 不落 Debug；错误信息脱敏，不泄漏内网 base URL |

**一句话**：功能与数值正确性全部通过；有效性结论是**诚实的"打平"而非"碾压"**——在能访问到的模型池里总有单一模型主导问题分布，编排打平最强单模型，真正的收益是"规避弱 worker"。测试过程中两次抓到**会伪造出"路由获胜"假象的测量 bug**，均已修复。

---

## 2. 测试范围与环境

### 被测组件（Rust workspace，9 crate）
| crate | 职责 |
|---|---|
| `fugu-core` | 公共类型、Router/Worker trait |
| `fugu-router` | SVF 重建（nalgebra 纯 Rust SVD）、适配矩阵加载、路由头 |
| `fugu-backbone-candle` | candle 加载 Qwen3-0.6B，覆盖 8 个路由矩阵（SVF），抽隐藏态 |
| `fugu-workers` | API worker 池、UserAgent 网关 provider、SSE 解析、错误脱敏 |
| `fugu-conductor` | workflow / ToolScale 解析、DAG、`run_ultra` |
| `fugu-coordinator` | 路由器 → 池子的实时协调路径 |
| `fugu-serve` | axum HTTP 服务（Trinity / Ultra 双引擎） |
| `fugu-train` | sep-CMA-ES / ES 训练、held-out 评估、orchestration 评测 |
| `fugu-cli` | 命令行入口 |

### 外部依赖
- 真实大模型经**本地 UserAgent 网关**（`127.0.0.1:58700/v1`，OpenAI 兼容，70+ 模型，单 base/key）。
- 路由器权重：Qwen3-0.6B + SVF 适配矩阵（safetensors）。

---

## 3. 自动化测试结果（89 通过）

`cargo test --workspace` → **89 passed; 0 failed; 0 ignored**。按 crate：

| crate / 测试文件 | 通过数 | 覆盖要点 |
|---|---:|---|
| `fugu-conductor` (lib) | 29 | workflow / ToolScale 解析、`resolve_slot` 越界与非法标签拒绝、`run_ultra`、错误脱敏 |
| `fugu-router` (lib) | 18 | SVF 重建数值（能量守恒）、显式转置、NaN/零/相对阈值守卫、路由头加载 |
| `fugu-workers` (lib) | 11 | 池构造、UserAgent base 归一化（无 `/v1/v1`）、SSE 仅取 `delta.content`、key 脱敏 Debug |
| `fugu-coordinator` (lib+集成) | 12 | 路由器→池协调、`coordinator.rs` 端到端桩 |
| `fugu-serve` (lib) | 7 | `parse_slots`（拒绝空 `@` 段 / env-key-name 引用）、Engine 分发、错误脱敏 |
| `fugu-train` (lib) | 4 | MockWorld、ES、`best_single_worker`、held-out 评估 |
| `fugu-core` (lib) | 3 | 公共类型 / trait |
| `fugu-router` (golden/loader) | 4 | golden 向量、safetensors 加载 |
| `fugu-backbone-candle` (tokenizer) | 1 | tokenizer 集成 |
| **合计** | **89** | |

静态检查：`cargo clippy --workspace --all-targets` **零告警零错误**。

---

## 4. 功能正确性验证

### 4.1 路由复现（`bin/verify37`）
37 例 fixture，路由器选 worker：

| 模式 | top-1 | top-3 |
|---|---|---|
| 默认（`apply_svf=true`） | **100%** | **100%** |
| `FUGU_NO_SVF=1`（base-only） | 95% | 100% |

复现并**超过**原文档记录的 95%。SVF 适配确有增益（95%→100%）。

### 4.2 真实大模型端到端（`bin/bench_real` / `fugu-serve`）
- 真实异构池（DeepSeek + 通义 + GLM，经网关）。
- 示例：问"法国首都"→ **Paris**（~3s，2 轮）；"96 是否偶数"→ 正确。
- 池子全程对外隐藏（对外像"一个模型"）。

### 4.3 Conductor / Fugu-Ultra
- 本地 Conductor 发射 workflow DAG（3-list / ToolScale 双格式）→ 本地池执行 → 端到端跑通。
- `resolve_slot` 仅接受范围内 `worker_<id>`，拒绝越界 / 非法标签（防止误路由到 "404"/域名）。

---

## 5. 有效性验证：编排能否打过最强单模型？

核心科学问题，全部用**真实大模型 + ground-truth 答案**，harness 报告数据本来的样子，**未调参制造获胜**。

| 实验 | 池 / 题集 | 关键数 | 结论 |
|---|---|---|---|
| Finding 1 | 强模型 + 12 易 / 30 难题 | oracle = best-single = 0.97，headroom **+0.000** | 有主导模型→编排无法超越 |
| Finding 2 | 弱池 30→60 题 | N=30 假象 +16.7%，N=60 收敛到 **+0.000** | 小样本噪声，非真互补 |
| Finding 3 | **GPQA-Diamond** 50 题试点，4 前沿模型 | best-single = oracle = **0.930**，headroom **+0.000** | 即便硬基准仍单模型主导 |
| Finding 0 | bench-real 真实池 | 路由 vs 随机 **+28 分** | 真实收益＝规避弱 worker |

### GPQA-Diamond 试点清洗后（43/50 完整样本，3 个可靠模型）
| worker | 准确率 |
|---|---|
| **qwen-3-7-max** | **0.930** |
| deepseek-v4-flash | 0.698 |
| zhipu-glm-5-2 | 0.419 |

best-single = per-Q oracle = 0.930 → **headroom +0.000**，held-out 路由 = best-single。
> 注：0.93 对 GPQA-Diamond 偏高，应是 50 题试点子集偏易/部分见过；**绝对值不是结论**，"单模型主导→路由无增益"的**相对结论**才稳健，且与 Finding 1/2 一致。

**有效性总结**：N=12/30/60 与 GPQA-Diamond 一致——能访问到的池里，要么前沿模型饱和、要么单一模型主导，**路由打平最强单模型，不劣化**；真正的、诚实的收益是**规避弱 worker（+28 vs 随机）**。要"超越最强单模型"需要一个没有单模型主导、真正各有专长的更广 SOTA 池，是基准设施工作，非短答 trivia。

---

## 6. 测试过程中发现并修复的缺陷

测试的核心价值——下列 bug 若未抓到，会得出**错误**结论：

| # | 缺陷 | 影响 | 修复 |
|---|---|---|---|
| 1 | `load_adapted_matrix` 用**形状推断转置**，方阵 k/v_proj 静默跳过 → 加载 Wᵀ | top-1 **49%**（≈瞎猜） | 改为**显式** `transpose` 参数 → **100%** |
| 1b | 我的 transformers 参考实现犯**同样**的错，两边都 49% | 误以为"铁证" | 教训：和你犯同样错的参照物啥都验证不了 |
| 2 | `reqwest::blocking` 在 async 上下文构造 → panic | worker 不可用 | 经 `spawn_blocking` 构造 |
| 3 | 502 错误体泄漏内网 base URL | 安全 | `redact_reqwest_error` 只返回类别 |
| 4 | `Slot` Debug / argv 泄漏 API key | 安全 | 手写脱敏 Debug；key 经 env 变量名引用 |
| 5 | `model@base@` 空段静默回退到错 key | 配置错误 | `parse_slots` 拒绝空 `@` 段 |
| 6 | `--conductor-format` 是 no-op | 功能 | `parse_any_workflow` 尊重格式 |
| 7 | ES `best_vec` 取噪声 max → >100% 假 gap | 评测虚高 | 改为对均值做 held-out 评估 |
| 8 | GPQA `max_tokens=2048` **截断推理**于 `\boxed` 之前 | 前沿模型跌破随机（gemini 0.14），**会伪造路由获胜** | `max_tokens=8000` + 鲁棒抽取 + 存原始响应 |
| 9 | 网关对部分调用返回 **HTTP 500**，被当作"答错" | gemini 50/50 全错，**会伪造路由获胜** | 重试错误对（3 轮）+ 丢弃全坏模型 + 完整样本分析 |

> 缺陷 8/9 尤其关键：两者若不修，都会**制造出"编排打赢单模型"的假象**——正是最该怀疑的那类结果。

---

## 7. 未覆盖 / 已知限制

- GPQA 为 **50 题试点子集**，非完整 GPQA-Diamond；绝对准确率偏高，仅用于相对结论。
- LiveCodeBench 未接入（需代码执行沙箱基准设施）。
- 网关对 `google-gemini-3-flash` 100% HTTP 500（provider/网关侧故障），该模型未纳入有效性分析。
- 真实大模型实验依赖外部网关可用性；结果随 provider 状态波动。
- 训练为 Mock/ES 演示规模，非论文级 sep-CMA-ES / GRPO 全量复现。

---

## 8. 生产加固（本轮修复，含两轮 Codex 对抗复验）

针对"距离上线生产的差距"评估中**确认为真**的问题逐项修复，每项带测试，并经 Codex 二次审核后再补修其追加发现：

| # | 问题（确认真实） | 修复 | 验证 |
|---|---|---|---|
| 1 | **超时不取消阻塞任务 → permit 泄漏**（压力下会拖垮并发） | 每请求 `deadline` 贯穿 `run_coordination`/`run_ultra`，每轮/每步前检查自终止；worker 重试受**累计时间预算**约束，孤儿任务存活上界从 `轮数×超时` 收敛到 **≈ 一次 worker 超时** | 协调器/Conductor deadline 单测；活体冒烟 |
| 2 | **入站无鉴权** | `/v1/*` 需 Bearer（`FUGU_SERVE_API_KEY`），**常量时间比较** + scheme 大小写不敏感；`/health`/`/ready` 公开；token 不打印 | 401/200 单测 + 大小写单测 + 活体 curl |
| 3 | **上游零重试**（已实测网关 500） | 仅对**瞬时**故障（超时/连接/5xx）指数退避重试，4xx/解码不重试，预算封顶；最终错误仍脱敏 | 本地 503→503→200 / 400 不重试 集成测试 |
| 4 | **可观测性近零** | 每请求 `req_id` + 结构化日志行（status/latency_ms/engine/turns）+ `x-request-id` 响应头 | 活体日志行 + 头部核对 |
| 5 | **`model` 回显误导监控** | 响应恒报实际服务方 `fugu`，忽略客户端 `model` | 单测 + 活体（请求 `gpt-9-fake` → 返回 `fugu`） |
| 6 | **SIGINT-only**（容器优雅关闭失效） | `shutdown_signal` 增加 SIGTERM（cfg(unix)，非 unix 回退） | 编译门控核对 |
| 7 | **无 readiness 区分** | 新增 `/ready`，与 `/health`（liveness）分离 | 单测 + 活体 200 |
| 8 | **请求体无上限** | 全局 `DefaultBodyLimit` 1 MiB → 413 | 超限单测 |
| 9 | **默认绑 0.0.0.0** | 默认 `127.0.0.1`（`--bind`/`FUGU_SERVE_BIND` 可改）；**非回环 + 无鉴权 + 无 `--allow-insecure` → 拒绝启动**（容器 footgun 改为启动即失败） | 活体 A/B/C 三态冒烟 |
| 10 | **无部署物** | 多阶段 `Dockerfile`（非 root、SIGTERM、`/health` HEALTHCHECK、TLS 由代理终结）+ `.dockerignore` | 构建配置审核 |

**残留（诚实声明，非缺陷）**：① 阻塞 I/O 无法强制取消单个在途上游调用，孤儿存活上界 = 一次 worker 超时（已最小化）；② POST 重试对 5xx 非幂等（业界 LLM 客户端通用做法，已用次数+时间双预算封顶并注释）；③ 进程内无 TLS（设计上由反向代理/Ingress 终结）；④ Prometheus 指标为后续工作（当前为结构化日志 + request-id）。

---

## 9. 复现方式

```bash
# 自动化测试 + 静态检查
cd rust && cargo test --workspace && cargo clippy --workspace --all-targets

# 路由复现（100%/100%）
cargo run -p fugu-backbone-candle --bin verify37 --release
FUGU_NO_SVF=1 cargo run -p fugu-backbone-candle --bin verify37 --release   # base-only 95%

# 真实端到端服务（key 经 env 变量名引用，不入 argv）
cargo run -p fugu-serve -- --model artifacts/qwen3-0.6b --slot-models "deepseek@<base>/v1@DEEPSEEK_KEY,qwen@<base>/v1@QWEN_KEY"

# 有效性实验
python scripts/route_experiment.py <questions.json> <features.json> <labels.json>   # Finding 1/2
python scripts/gpqa_experiment.py && python scripts/gpqa_retry_clean.py             # Finding 3 (GPQA)
```

详见 `rust/crates/fugu-backbone-candle/bench/RESULTS.md`（有效性实验全记录）与 `rust/README.md`。
