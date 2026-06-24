# WeChat 03 Rust Workspace

Title text: Rust Workspace 结构

Create a clean technical architecture diagram of the Rust crates:
- fugu-core: 类型 / 常量 / trait
- fugu-workers: Mock / ApiWorker
- fugu-conductor: DAG 解析 + 执行
- fugu-coordinator: step_trinity 循环
- fugu-router: SVF / head 数学
- fugu-backbone-candle: Qwen3 前向
- fugu-train: ES 自训练
- fugu-serve: OpenAI 兼容服务

Layout: fugu-core as the foundation node in the left center. Other crates branch from it. fugu-router connects to fugu-backbone-candle. fugu-coordinator, fugu-conductor, fugu-workers, and fugu-backbone-candle converge into fugu-serve on the right.

Use thin technical connector lines, crate boxes, small Rust gear motifs, and clear hierarchy.

