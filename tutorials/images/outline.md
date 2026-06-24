---
provider: built-in imagegen + local SVG renderer
model: imagegen
style: editorial technical infographic
wechat_size: 1536x1024
xhs_size: 1080x1440
---

# 配图生成大纲

本目录用于保存 `tutorials/公众号.md` 和 `tutorials/小红书.md` 的发布配图。

## 公众号横版图

1. `wechat/01-cover.png` - 封面：Rust 重写 Fugu，一个模型指挥一群模型
2. `wechat/02-core-mechanism.png` - 核心机制：小路由器 + 隐藏 worker 池
3. `wechat/03-rust-workspace.png` - Rust workspace crate 结构
4. `wechat/04-false-49.png` - 49% 假结论终端图
5. `wechat/05-pass-100.png` - 100%/100% PASS 终端图
6. `wechat/06-real-pool-paris.png` - DeepSeek + 通义真实池返回 Paris
7. `wechat/07-ultra-dag.png` - Fugu-Ultra / Conductor DAG 执行
8. `wechat/08-reward-curve.png` - Conductor GRPO 奖励曲线
9. `wechat/09-footer.png` - 尾图：仓库与开源提示

## 小红书竖版图卡

1. `xhs/01-cover.png` - 封面图卡
2. `xhs/02-what-is-fugu.png` - 它到底是什么
3. `xhs/03-three-things.png` - 我做了 3 件事
4. `xhs/04-bug-49-to-100.png` - 最离谱的 bug
5. `xhs/05-real-orchestration.png` - 一条命令跑真实编排
6. `xhs/06-mac-enough.png` - M4 36G 够跑吗

## 生成命令模板

本地 PNG 可通过以下命令重建：

```bash
node tutorials/images/generate-local-assets.mjs
for f in tutorials/images/wechat/*.svg tutorials/images/xhs/*.svg; do
  out="${f%.svg}.png"
  case "$f" in tutorials/images/wechat/*) size="1536,1024" ;; *) size="1080,1440" ;; esac
  "$HOME/Library/Caches/ms-playwright/chromium_headless_shell-1194/chrome-mac/headless_shell" \
    --headless --no-sandbox --disable-gpu --hide-scrollbars \
    --screenshot="$out" --window-size="$size" "file://$PWD/$f"
done
```

原始 `gpt-image-2` prompt 仍保存在 `prompts/`，可用于重跑更写实的 AI 版本：把
`prompts/` 下对应的 prompt 文件喂给任意支持 `gpt-image-2`（或同类）的图像生成
工具，输出到 `tutorials/images/<平台>/` 对应文件，尺寸横版 1536x1024 / 竖版
1080x1440 即可。（本仓库不绑定任何特定的本地生成脚本。）
