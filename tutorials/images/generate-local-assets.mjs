import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const outRoot = new URL(".", import.meta.url).pathname;

const colors = {
  bg: "#0b1020",
  panel: "#111827",
  panel2: "#162032",
  line: "#26344d",
  text: "#f8fafc",
  muted: "#b8c3d9",
  cyan: "#38bdf8",
  green: "#34d399",
  amber: "#fbbf24",
  red: "#fb7185",
  violet: "#a78bfa",
};

function esc(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function ensureDir(path) {
  mkdirSync(dirname(path), { recursive: true });
}

function text(lines, x, y, opts = {}) {
  const {
    size = 36,
    fill = colors.text,
    weight = 600,
    line = 1.25,
    anchor = "start",
    family = "PingFang SC, Hiragino Sans GB, Microsoft YaHei, Arial, sans-serif",
    mono = false,
  } = opts;
  const font = mono ? "SFMono-Regular, Menlo, Consolas, monospace" : family;
  const arr = Array.isArray(lines) ? lines : [lines];
  return `<text x="${x}" y="${y}" text-anchor="${anchor}" font-family="${font}" font-size="${size}" font-weight="${weight}" fill="${fill}">
${arr.map((l, i) => `<tspan x="${x}" dy="${i === 0 ? 0 : size * line}">${esc(l)}</tspan>`).join("\n")}
</text>`;
}

function rect(x, y, w, h, opts = {}) {
  const {
    fill = colors.panel,
    stroke = colors.line,
    sw = 2,
    rx = 16,
    opacity = 1,
    dash = "",
  } = opts;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
}

function line(x1, y1, x2, y2, opts = {}) {
  const { stroke = colors.cyan, sw = 4, opacity = 1, dash = "", arrow = true } = opts;
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${sw}" stroke-opacity="${opacity}" ${dash ? `stroke-dasharray="${dash}"` : ""} ${arrow ? `marker-end="url(#arrow)"` : ""}/>`;
}

function chip(x, y, w, h, label, color = colors.cyan) {
  const pins = [];
  for (let i = 0; i < 6; i++) {
    pins.push(`<rect x="${x - 10}" y="${y + 18 + i * ((h - 36) / 5)}" width="10" height="5" fill="${color}" opacity=".55"/>`);
    pins.push(`<rect x="${x + w}" y="${y + 18 + i * ((h - 36) / 5)}" width="10" height="5" fill="${color}" opacity=".55"/>`);
  }
  return `${pins.join("")}${rect(x, y, w, h, { fill: "#0f172a", stroke: color, sw: 3, rx: 18 })}
${text(label, x + w / 2, y + h / 2 + 12, { size: 26, anchor: "middle", fill: colors.text, weight: 700 })}`;
}

function badge(label, x, y, color = colors.cyan, size = 28) {
  return `${rect(x, y, label.length * size * 0.55 + 46, size + 26, { fill: "#101a2c", stroke: color, sw: 2, rx: 14 })}
${text(label, x + 23, y + size + 2, { size, fill: color, weight: 700 })}`;
}

function terminal(lines, x, y, w, h, accent = colors.green) {
  const dots = `<circle cx="${x + 28}" cy="${y + 28}" r="7" fill="${colors.red}"/>
<circle cx="${x + 52}" cy="${y + 28}" r="7" fill="${colors.amber}"/>
<circle cx="${x + 76}" cy="${y + 28}" r="7" fill="${colors.green}"/>`;
  return `${rect(x, y, w, h, { fill: "#050816", stroke: accent, sw: 3, rx: 18 })}
${dots}
${text(lines, x + 34, y + 82, { size: 27, fill: colors.text, weight: 500, mono: true, line: 1.38 })}`;
}

function bg(w, h) {
  const grid = [];
  for (let x = 0; x <= w; x += 64) grid.push(`<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="${colors.line}" stroke-opacity=".18"/>`);
  for (let y = 0; y <= h; y += 64) grid.push(`<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="${colors.line}" stroke-opacity=".18"/>`);
  return `<rect width="${w}" height="${h}" fill="${colors.bg}"/>
<radialGradient id="glowC" cx="30%" cy="20%" r="70%"><stop offset="0%" stop-color="${colors.cyan}" stop-opacity=".20"/><stop offset="100%" stop-color="${colors.bg}" stop-opacity="0"/></radialGradient>
<radialGradient id="glowA" cx="80%" cy="80%" r="55%"><stop offset="0%" stop-color="${colors.amber}" stop-opacity=".13"/><stop offset="100%" stop-color="${colors.bg}" stop-opacity="0"/></radialGradient>
<rect width="${w}" height="${h}" fill="url(#glowC)"/>
<rect width="${w}" height="${h}" fill="url(#glowA)"/>
${grid.join("")}`;
}

function root(w, h, body) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
<defs>
  <marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto">
    <path d="M2,2 L10,6 L2,10 Z" fill="${colors.cyan}"/>
  </marker>
  <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
    <feDropShadow dx="0" dy="16" stdDeviation="16" flood-color="#000" flood-opacity=".28"/>
  </filter>
</defs>
${bg(w, h)}
${body}
</svg>`;
}

function save(rel, svg) {
  const path = join(outRoot, rel);
  ensureDir(path);
  writeFileSync(path, svg, "utf8");
}

function node(x, y, w, h, title, sub, color = colors.cyan) {
  return `${rect(x, y, w, h, { fill: "#101827", stroke: color, sw: 2, rx: 16 })}
${text(title, x + w / 2, y + 42, { size: 26, anchor: "middle", fill: colors.text, weight: 800 })}
${sub ? text(sub, x + w / 2, y + 82, { size: 18, anchor: "middle", fill: colors.muted, weight: 500 }) : ""}`;
}

const W = 1536;
const H = 1024;
const PW = 1080;
const PH = 1440;

save("wechat/01-cover.svg", root(W, H, `
${text("用 Rust 重写 Fugu", 88, 140, { size: 78, weight: 900 })}
${text("一个模型，指挥一群模型", 92, 214, { size: 38, fill: colors.muted })}
${badge("100%/100%", 92, 780, colors.green, 32)}
${badge("DeepSeek + 通义", 340, 780, colors.cyan, 32)}
${badge("Mac 实跑", 690, 780, colors.amber, 32)}
${chip(590, 390, 330, 150, "Qwen3-0.6B Router", colors.cyan)}
${["GPT", "Claude", "Gemini", "DeepSeek", "通义"].map((n, i) => {
  const x = 1040 + (i % 2) * 210;
  const y = 260 + Math.floor(i / 2) * 150;
  return `${line(920, 465, x, y + 46, { stroke: i % 2 ? colors.green : colors.cyan, opacity: .8 })}
${node(x, y, 170, 92, n, "worker", i % 2 ? colors.green : colors.violet)}`;
}).join("")}
${rect(1000, 220, 480, 470, { fill: "#08111f", stroke: colors.violet, sw: 2, rx: 28, opacity: .62, dash: "12 10" })}
${text("hidden worker pool", 1240, 715, { size: 28, anchor: "middle", fill: colors.violet })}
${text("Fugu", 105, 520, { size: 108, fill: colors.amber, weight: 900 })}
<path d="M220 570 C285 530 365 545 390 612 C350 675 265 692 205 642 C175 630 172 598 220 570Z" fill="${colors.amber}" opacity=".9"/>
<circle cx="305" cy="592" r="9" fill="${colors.bg}"/>
`));

save("wechat/02-core-mechanism.svg", root(W, H, `
${text("Fugu 核心机制", 88, 120, { size: 68, weight: 900 })}
${node(90, 390, 240, 150, "1 用户", "一个问题", colors.amber)}
${chip(430, 365, 330, 200, "2 路由器", colors.cyan)}
${text("Qwen3-0.6B + Head", 595, 500, { size: 22, anchor: "middle", fill: colors.muted })}
${text("自己不答题", 595, 532, { size: 22, anchor: "middle", fill: colors.red })}
${rect(850, 255, 430, 420, { fill: "#08111f", stroke: colors.violet, sw: 2, rx: 28, opacity: .68, dash: "10 10" })}
${text("3 隐藏 worker 池", 1065, 318, { size: 32, anchor: "middle", fill: colors.violet, weight: 800 })}
${["GPT-5", "Claude", "Gemini", "DeepSeek", "通义"].map((n, i) => node(905 + (i % 2) * 180, 360 + Math.floor(i / 2) * 92, 150, 62, n, "", i % 2 ? colors.green : colors.cyan)).join("")}
${node(1320, 398, 150, 140, "4 返回", "model: fugu", colors.green)}
${line(330, 465, 430, 465)}
${line(760, 465, 850, 465)}
${line(1280, 465, 1320, 465, { stroke: colors.green })}
${line(760, 548, 595, 640, { stroke: colors.amber, dash: "8 8", opacity: .8 })}
${line(595, 640, 430, 548, { stroke: colors.amber, dash: "8 8", opacity: .8 })}
`));

save("wechat/03-rust-workspace.svg", root(W, H, `
${text("Rust Workspace 结构", 88, 116, { size: 64, weight: 900 })}
${node(92, 420, 260, 130, "fugu-core", "类型 / 常量 / trait", colors.amber)}
${[
  [465, 210, "fugu-workers", "Mock / ApiWorker", colors.green],
  [465, 365, "fugu-conductor", "DAG 解析 + 执行", colors.cyan],
  [465, 520, "fugu-coordinator", "step_trinity 循环", colors.cyan],
  [465, 675, "fugu-router", "SVF / head 数学", colors.violet],
  [820, 675, "fugu-backbone-candle", "Qwen3 前向", colors.violet],
  [465, 830, "fugu-train", "ES 自训练", colors.amber],
  [1120, 455, "fugu-serve", "OpenAI 兼容服务", colors.green],
].map(([x,y,a,b,c]) => node(x,y,280,105,a,b,c)).join("")}
${[[352,485,465,260],[352,485,465,415],[352,485,465,570],[352,485,465,725],[352,485,465,880],[745,728,820,728],[745,260,1120,505],[745,415,1120,505],[745,570,1120,505],[1100,728,1230,560]].map(([x1,y1,x2,y2]) => line(x1,y1,x2,y2,{opacity:.75})).join("")}
${text("8 crates · pure Rust orchestration", 90, 910, { size: 30, fill: colors.muted })}
`));

save("wechat/04-false-49.svg", root(W, H, `
${text("自洽 ≠ 正确", 88, 120, { size: 68, weight: 900 })}
${terminal(["$ FUGU_APPLY_SVF=1 verify37", "[verify37] 37 cases", "  agent 18/37 = 49%", "  role  20/37 = 54%", "  FAIL - drift from reference"], 95, 250, 870, 450, colors.red)}
${badge("transformers 参考也是 49%", 1020, 274, colors.red, 30)}
${[0,1,2,3].map(i => `${rect(1040 + i*84, 420 + i*22, 118, 88, { fill: "#1b2335", stroke: colors.red, rx: 10 })}
${text(i%2 ? "W" : "Wᵀ", 1099 + i*84, 475 + i*22, { size: 34, anchor: "middle", fill: i%2 ? colors.muted : colors.red, weight: 900 })}`).join("")}
${text(["方阵 k/v 转置", "被形状判断静默跳过"], 1030, 700, { size: 36, fill: colors.text, weight: 800 })}
`));

save("wechat/05-pass-100.svg", root(W, H, `
${text("显式转置后：100%/100%", 88, 120, { size: 64, weight: 900 })}
${terminal(["$ verify37", "[verify37] 37 cases", "  agent 37/37 = 100%", "  role  37/37 = 100%", "  PASS - candle backbone faithful"], 95, 250, 900, 450, colors.green)}
${badge("PASS", 1060, 275, colors.green, 44)}
${[0,1,2,3].map(i => `${rect(1060 + (i%2)*145, 440 + Math.floor(i/2)*118, 120, 82, { fill: "#0f2a24", stroke: colors.green, rx: 10 })}
${text("W", 1120 + (i%2)*145, 492 + Math.floor(i/2)*118, { size: 38, anchor: "middle", fill: colors.green, weight: 900 })}`).join("")}
${text(["显式声明转置", "方阵也不会漏"], 1055, 725, { size: 36, fill: colors.text, weight: 800 })}
`));

save("wechat/06-real-pool-paris.svg", root(W, H, `
${text("真实异构池：DeepSeek + 通义", 88, 112, { size: 62, weight: 900 })}
${terminal(["[serve] worker pool: API (2 slots)", "deepseek-chat@https://api.deepseek.com/v1", "qwen-plus@https://dashscope.aliyuncs.com/compatible-mode/v1", "[serve] router: candle Qwen3-0.6B + trained head", "", "curl /v1/chat/completions", "问：法国的首都是哪？", "答：The capital of France is Paris.", "model: fugu · fugu_turns: 2 · 3 秒"], 74, 210, 980, 640, colors.cyan)}
${chip(1120, 285, 280, 116, "Qwen3 Router", colors.cyan)}
${node(1135, 480, 250, 86, "DeepSeek", "worker endpoint", colors.green)}
${node(1135, 600, 250, 86, "通义", "worker endpoint", colors.amber)}
${badge("keys hidden", 1150, 750, colors.violet, 30)}
${line(1260,401,1260,480,{stroke:colors.green})}
${line(1260,401,1260,600,{stroke:colors.amber})}
`));

save("wechat/07-ultra-dag.svg", root(W, H, `
${text("Fugu-Ultra：Conductor 生成 DAG", 88, 112, { size: 60, weight: 900 })}
${terminal(["[serve] engine: Fugu-Ultra", "[serve] conductor: deepseek-chat@.../v1", "问：算 12×8，再说结果是不是偶数", "→ The result is 96, which is even."], 84, 705, 1010, 210, colors.green)}
${node(110, 285, 270, 110, "Conductor", "生成工作流 DAG", colors.amber)}
${node(520, 230, 230, 95, "1 计算", "12×8 = 96", colors.cyan)}
${node(805, 360, 230, 95, "2 判断", "96 是偶数", colors.violet)}
${node(1090, 490, 250, 95, "3 汇总回答", "96, even", colors.green)}
${line(380,340,520,278)}
${line(750,278,805,408)}
${line(1035,408,1090,538)}
${rect(470, 540, 760, 100, { fill: "#08111f", stroke: colors.line, rx: 22, opacity: .76 })}
${text("worker 池执行节点，Conductor 只负责安排 DAG", 850, 602, { size: 30, anchor: "middle", fill: colors.muted })}
`));

save("wechat/08-reward-curve.svg", root(W, H, `
${text("编排是否有效，看整体能否超过最强单模型", 88, 112, { size: 52, weight: 900 })}
${rect(100, 220, 920, 610, { fill: "#0f172a", stroke: colors.line, rx: 22 })}
${[0,1,2,3,4].map(i => `<line x1="180" y1="${720-i*100}" x2="950" y2="${720-i*100}" stroke="${colors.line}" stroke-opacity=".65"/>`).join("")}
${[0,1,2,3,4,5].map(i => `<line x1="${180+i*154}" y1="300" x2="${180+i*154}" y2="720" stroke="${colors.line}" stroke-opacity=".45"/>`).join("")}
<polyline points="180,690 335,650 490,600 645,535 800,445 950,320" fill="none" stroke="${colors.green}" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
${badge("0.70", 185, 715, colors.amber, 26)}
${badge("1.70", 850, 245, colors.green, 32)}
${text("训练进程", 515, 790, { size: 28, anchor: "middle", fill: colors.muted })}
${text("Reward", 145, 270, { size: 28, fill: colors.muted })}
${badge("11 项评测中 10 项第一", 1080, 330, colors.cyan, 30)}
${badge("LiveCodeBench pass@1 86.2%", 1080, 450, colors.green, 30)}
${text(["整体编排", "打过最强单模型"], 1090, 620, { size: 42, fill: colors.text, weight: 900 })}
`));

save("wechat/09-footer.svg", root(W, H, `
${text("代码与教程全开源", 88, 130, { size: 70, weight: 900 })}
${text("一个模型，指挥一群模型", 92, 205, { size: 38, fill: colors.muted })}
${rect(94, 320, 760, 180, { fill: "#0f172a", stroke: colors.cyan, rx: 22 })}
${text("github.com/trotsky1997/OpenFugu", 130, 425, { size: 40, fill: colors.cyan, weight: 800, mono: true })}
${rect(1000, 275, 260, 260, { fill: "#101827", stroke: colors.muted, rx: 8 })}
${text("QR 占位", 1130, 420, { size: 40, anchor: "middle", fill: colors.muted, weight: 800 })}
${chip(270, 660, 280, 110, "router", colors.cyan)}
${["GPT","Claude","DeepSeek","通义"].map((n,i)=> `${line(550,715,760+i*130,670+(i%2)*90,{stroke:i%2?colors.green:colors.amber})}${node(760+i*130,635+(i%2)*90,105,70,n,"",i%2?colors.green:colors.amber)}`).join("")}
`));

function phoneCard(title, body) {
  return root(PW, PH, `
${rect(54, 54, PW - 108, PH - 108, { fill: "#0e1628", stroke: colors.line, rx: 34 })}
${text(title, 90, 160, { size: 70, weight: 900 })}
${body}
`);
}

save("xhs/01-cover.svg", phoneCard("用 Rust 重写 Fugu", `
${text("一个模型，指挥一群大模型", 94, 245, { size: 38, fill: colors.muted })}
${chip(330, 470, 420, 150, "Qwen3 Router", colors.cyan)}
${["GPT","Claude","DeepSeek","通义"].map((n,i)=> `${line(540,620,180+i*230,815,{stroke:i%2?colors.green:colors.amber})}${node(120+i*230,815,170,90,n,"worker",i%2?colors.green:colors.amber)}`).join("")}
${badge("100%/100%", 110, 1135, colors.green, 40)}
${badge("Mac 实跑", 110, 1235, colors.cyan, 40)}
${badge("DeepSeek + 通义", 500, 1235, colors.amber, 40)}
`));

save("xhs/02-what-is-fugu.svg", phoneCard("Fugu 到底是什么？", `
${text(["不是会答题的大模型", "而是会派活的小模型"], 100, 310, { size: 48, fill: colors.text, weight: 900, line: 1.45 })}
${node(92, 560, 220, 105, "你问它", "一个问题", colors.amber)}
${node(430, 560, 220, 105, "它不答", "只做路由", colors.red)}
${node(760, 560, 220, 105, "选模型", "GPT / Claude", colors.cyan)}
${line(312,612,430,612)}
${line(650,612,760,612)}
${chip(315, 790, 450, 140, "小路由器", colors.cyan)}
${rect(180, 1020, 720, 125, { fill: "#08111f", stroke: colors.violet, rx: 28, opacity: .72, dash: "10 10" })}
${text("隐藏 worker 池", 540, 1100, { size: 42, anchor: "middle", fill: colors.violet, weight: 900 })}
${text("对外像一个模型，背后是一支队伍", 100, 1280, { size: 36, fill: colors.green, weight: 800 })}
`));

save("xhs/03-three-things.svg", phoneCard("我做了 3 件事", `
${[
  ["1", "路由 100%/100% 复现", colors.green],
  ["2", "Mac 跑通真实异构池", colors.cyan],
  ["3", "抓出隐藏转置 bug", colors.amber],
].map(([n,l,c],i)=> `${rect(110, 300+i*170, 860, 120, { fill: "#101827", stroke: c, rx: 24 })}
${text(n, 165, 378+i*170, { size: 50, fill: c, weight: 900 })}
${text(l, 240, 374+i*170, { size: 42, fill: colors.text, weight: 850 })}`).join("")}
${rect(110, 895, 860, 300, { fill: "#08111f", stroke: colors.violet, rx: 28 })}
${text("为什么用 Rust？", 150, 975, { size: 44, fill: colors.violet, weight: 900 })}
${text(["单个二进制", "部署即跑", "密钥不落盘"], 150, 1055, { size: 42, fill: colors.text, weight: 800, line: 1.5 })}
`));

save("xhs/04-bug-49-to-100.svg", phoneCard("最离谱的 bug", `
${rect(95, 285, 410, 395, { fill: "#1d111a", stroke: colors.red, rx: 28 })}
${rect(575, 285, 410, 395, { fill: "#0d221c", stroke: colors.green, rx: 28 })}
${text("错误加载", 300, 365, { size: 42, anchor: "middle", fill: colors.red, weight: 900 })}
${text("49%", 300, 505, { size: 106, anchor: "middle", fill: colors.red, weight: 900 })}
${text("修复后", 780, 365, { size: 42, anchor: "middle", fill: colors.green, weight: 900 })}
${text("100%/100%", 780, 505, { size: 76, anchor: "middle", fill: colors.green, weight: 900 })}
${text(["方阵 k/v 转置", "被形状判断静默跳过"], 110, 835, { size: 46, fill: colors.text, weight: 900, line: 1.45 })}
${rect(360, 1065, 360, 130, { fill: "#101827", stroke: colors.amber, rx: 22 })}
${text("自洽 ≠ 正确", 540, 1148, { size: 46, anchor: "middle", fill: colors.amber, weight: 900 })}
`));

save("xhs/05-real-orchestration.svg", phoneCard("一条命令跑真实编排", `
${terminal(["fugu-serve --model qwen3-0.6b", "--slot-models \"deepseek + qwen\""], 95, 280, 890, 220, colors.cyan)}
${chip(330, 590, 420, 130, "Qwen3 路由器", colors.cyan)}
${node(125, 830, 260, 105, "DeepSeek", "worker", colors.green)}
${node(695, 830, 260, 105, "通义", "worker", colors.amber)}
${line(440,720,255,830,{stroke:colors.green})}
${line(640,720,825,830,{stroke:colors.amber})}
${text(["问：法国首都是哪？", "答：Paris"], 115, 1060, { size: 50, fill: colors.text, weight: 900, line: 1.5 })}
${badge("3 秒", 120, 1250, colors.green, 34)}
${badge("2 轮", 345, 1250, colors.cyan, 34)}
${badge("model: fugu", 560, 1250, colors.amber, 34)}
`));

save("xhs/06-mac-enough.svg", phoneCard("M4 36G 够跑吗？", `
${text("够！", 820, 245, { size: 88, anchor: "middle", fill: colors.green, weight: 900 })}
${chip(300, 360, 480, 170, "36G unified memory", colors.green)}
${[
  ["Qwen3-0.6B 路由器", "CPU ~2s", colors.cyan],
  ["Conductor 3B Q4", "约 2G", colors.amber],
  ["本地 7B worker", "十几 G", colors.green],
].map(([a,b,c],i)=> `${rect(110, 650+i*170, 860, 120, { fill: "#101827", stroke: c, rx: 24 })}
${text(a, 150, 725+i*170, { size: 42, fill: colors.text, weight: 850 })}
${text(b, 790, 725+i*170, { size: 40, fill: c, anchor: "middle", weight: 900 })}`).join("")}
${text("Mac 上优先 MLX / Ollama", 110, 1240, { size: 44, fill: colors.violet, weight: 900 })}
`));

