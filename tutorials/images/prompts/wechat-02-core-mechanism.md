# WeChat 02 Core Mechanism

Title text: Fugu 核心机制

Create a clear left-to-right flowchart:
1. 用户：一个问题
2. 路由器：Qwen3-0.6B + Head, 自己不答题
3. 隐藏 worker 池：GPT-5, Claude, Gemini, DeepSeek, 通义
4. 返回：一个答案, model: fugu

Visual relationships: the router chooses exactly one worker per turn, worker output returns to the router, final answer returns to the user. The worker pool should look visually hidden behind a translucent panel, while the router is the foreground decision maker.

Use numbered steps, arrows, and compact labels. Make the concept legible at a glance.

