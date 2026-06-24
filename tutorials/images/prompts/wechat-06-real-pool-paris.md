# WeChat 06 Real Pool Paris

Title text: 真实异构池：DeepSeek + 通义

Create a dark terminal and service dashboard hybrid. Show these exact key lines in a large terminal panel:

[serve] worker pool: API (2 slots)
deepseek-chat@https://api.deepseek.com/v1
qwen-plus@https://dashscope.aliyuncs.com/compatible-mode/v1
[serve] router: candle Qwen3-0.6B + trained head

curl /v1/chat/completions
问：法国的首都是哪？
答：The capital of France is Paris.
model: fugu · fugu_turns: 2 · 3 秒

Visual relationships: local router node on the left, two remote worker endpoints on the right, final public response masks the pool behind model: fugu. Add a small "keys hidden" shield icon.

Keep all labels sparse and legible.

