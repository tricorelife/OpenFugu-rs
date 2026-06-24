// OpenFugu — Apache-2.0. Faithful reimplementation of the Fugu-Ultra Conductor
// execution engine (openfugu/ultra.py): parse a Conductor completion into three
// equal-length lists (model_id / subtasks / access_list) forming a DAG, then
// execute it in topological order with access-list visibility injection.

use std::time::Instant;

use fugu_core::{truncate_chars, Message, Worker, RUN_DEADLINE_MSG};
use regex::Regex;

pub const MAX_STEPS: usize = 5; // [DOC] Conductor workflows up to 5 steps

// ---- a Python-literal value (the element type the 3 lists hold) -------------
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PyVal {
    Int(i64),
    Str(String),
    List(Vec<PyVal>),
}

impl PyVal {
    /// Coerce to int the way the executor does (`int(mid)`); strings that look
    /// like ints are accepted, mirroring the CSV fallback's `int(x)`.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            PyVal::Int(i) => Some(*i),
            PyVal::Str(s) => s.trim().parse().ok(),
            PyVal::List(_) => None,
        }
    }
    pub fn as_str(&self) -> String {
        match self {
            PyVal::Int(i) => i.to_string(),
            PyVal::Str(s) => s.clone(),
            PyVal::List(_) => String::new(),
        }
    }
    fn is_empty_marker(&self) -> bool {
        match self {
            PyVal::List(v) => v.is_empty(),
            PyVal::Str(s) => s.is_empty(),
            _ => false,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ConductorError {
    /// `access_list[step]` names a step that is not strictly earlier (not a DAG order).
    ForwardRef { step: usize, pos: i64 },
    /// One of model_id / subtasks / access_list was missing or empty.
    MissingLists,
    /// The three lists were not equal length.
    UnequalLength(usize, usize, usize),
    /// A model_id could not be coerced to an int (Python `int(mid)` would raise).
    InvalidModelId(String),
    /// A worker call failed (transport/provider error).
    Worker(String),
    /// The worker pool / slot-label list was empty.
    EmptyWorkerPool,
    /// The run tripped its wall-clock deadline before finishing.
    Deadline,
}

impl ConductorError {
    /// A fixed, non-leaky category for HTTP responses. The variant payloads may
    /// contain conductor-controlled text (e.g. `InvalidModelId`) or upstream
    /// detail, so the full `Display` goes only to server logs — never to clients.
    pub fn redacted(&self) -> &'static str {
        match self {
            ConductorError::Worker(_) => "upstream worker failed",
            ConductorError::EmptyWorkerPool => "server misconfiguration: empty worker pool",
            // exact sentinel so the server can map this to 504 (not 502)
            ConductorError::Deadline => RUN_DEADLINE_MSG,
            ConductorError::ForwardRef { .. }
            | ConductorError::MissingLists
            | ConductorError::UnequalLength(..)
            | ConductorError::InvalidModelId(_) => "conductor produced an invalid workflow",
        }
    }
}

impl std::fmt::Display for ConductorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConductorError::ForwardRef { step, pos } => write!(
                f,
                "step {step} references future/own step {pos} (not a DAG order)"
            ),
            ConductorError::MissingLists => {
                write!(f, "workflow missing one of model_id/subtasks/access_list")
            }
            ConductorError::UnequalLength(a, b, c) => {
                write!(f, "lists unequal length: {a}/{b}/{c}")
            }
            ConductorError::InvalidModelId(m) => write!(f, "model_id not an int: {m}"),
            ConductorError::Worker(e) => write!(f, "worker call failed: {e}"),
            ConductorError::EmptyWorkerPool => write!(f, "worker pool is empty"),
            ConductorError::Deadline => write!(f, "{RUN_DEADLINE_MSG}"),
        }
    }
}

impl std::error::Error for ConductorError {}

// ---- smart-quote normalization ('' "" -> ' " ) ------------------------------
fn normalize_smart_quotes(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{201C}' | '\u{201D}' => '"',
            '\u{2018}' | '\u{2019}' => '\'',
            other => other,
        })
        .collect()
}

// ---- a minimal Python-literal parser (covers ast.literal_eval's subset) ------
// Handles ints, single/double-quoted strings, and nested lists — exactly the
// shapes the 3 lists take. Whitespace-tolerant. Returns None on anything else,
// so callers fall through to the CSV fallback, like the Python.
struct LitParser<'a> {
    chars: Vec<char>,
    i: usize,
    _src: &'a str,
}

impl<'a> LitParser<'a> {
    fn new(s: &'a str) -> Self {
        LitParser {
            chars: s.chars().collect(),
            i: 0,
            _src: s,
        }
    }
    fn skip_ws(&mut self) {
        while self.i < self.chars.len() && self.chars[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<char> {
        self.chars.get(self.i).copied()
    }
    fn parse_value(&mut self) -> Option<PyVal> {
        self.skip_ws();
        match self.peek()? {
            '[' => self.parse_list(),
            '\'' | '"' => self.parse_string(),
            c if c == '-' || c.is_ascii_digit() => self.parse_int(),
            _ => None,
        }
    }
    fn parse_list(&mut self) -> Option<PyVal> {
        self.i += 1; // consume '['
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            match self.peek()? {
                ']' => {
                    self.i += 1;
                    return Some(PyVal::List(out));
                }
                ',' => {
                    self.i += 1;
                }
                _ => out.push(self.parse_value()?),
            }
        }
    }
    fn parse_string(&mut self) -> Option<PyVal> {
        let quote = self.chars[self.i];
        self.i += 1;
        let mut s = String::new();
        while let Some(c) = self.peek() {
            self.i += 1;
            if c == '\\' {
                // decode the common escapes ast.literal_eval/json would, so
                // 'a\nb' yields a real newline (not the letter 'n'). Unknown
                // escapes keep the following char verbatim.
                if let Some(n) = self.peek() {
                    self.i += 1;
                    s.push(match n {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '0' => '\0',
                        other => other, // \\ \' \" and anything else -> the char itself
                    });
                }
            } else if c == quote {
                return Some(PyVal::Str(s));
            } else {
                s.push(c);
            }
        }
        None // unterminated
    }
    fn parse_int(&mut self) -> Option<PyVal> {
        let start = self.i;
        if self.peek() == Some('-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        let lit: String = self.chars[start..self.i].iter().collect();
        lit.parse().ok().map(PyVal::Int)
    }
    fn parse_top(&mut self) -> Option<PyVal> {
        let v = self.parse_value()?;
        self.skip_ws();
        if self.i == self.chars.len() {
            Some(v)
        } else {
            None // trailing junk -> not a clean literal
        }
    }
}

/// Extract the first balanced `[...]` substring, respecting quotes/escapes.
/// Faithful to ultra.py `_balanced_list`.
pub fn balanced_list(after: &str) -> Option<String> {
    let mut depth = 0i32;
    let mut start: Option<usize> = None;
    let mut quote: Option<char> = None;
    let mut esc = false;
    let chars: Vec<char> = after.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if esc {
            esc = false;
            continue;
        }
        if ch == '\\' {
            esc = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            continue;
        }
        if ch == '[' {
            if depth == 0 {
                start = Some(i);
            }
            depth += 1;
        } else if ch == ']' {
            depth -= 1;
            if depth == 0 {
                if let Some(s) = start {
                    return Some(chars[s..=i].iter().collect());
                }
            }
        }
    }
    None
}

/// Find `label: [ ... ]` then parse via literal -> CSV fallback. Faithful to
/// ultra.py `extract_list` (the json.loads middle step is subsumed by the
/// literal parser, which already accepts double-quoted strings).
pub fn extract_list(text: &str, labels: &[&str]) -> Vec<PyVal> {
    let tag = labels
        .iter()
        .map(|l| regex::escape(l))
        .collect::<Vec<_>>()
        .join("|");
    let re = Regex::new(&format!(r"(?i)({tag})\s*[:=]\s*")).expect("valid regex");
    let m = match re.find(text) {
        Some(m) => m,
        None => return Vec::new(),
    };
    let raw = match balanced_list(&text[m.end()..]) {
        Some(r) => r,
        None => return Vec::new(),
    };
    let raw = normalize_smart_quotes(&raw);
    let raw = raw.trim();

    if let Some(PyVal::List(items)) = LitParser::new(raw).parse_top() {
        return items;
    }
    // CSV fallback: strip [], split on ',', trim quotes/spaces, int if all-digits.
    raw.trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|x| x.trim().trim_matches(|c| c == '"' || c == '\'').trim())
        .filter(|x| !x.is_empty())
        .map(|x| {
            // all-digit -> Int (like Python `int(x) if x.isdigit()`), but a value
            // too large for i64 degrades to Str instead of panicking (Python int
            // is arbitrary precision; such a model_id/access value is not real).
            if !x.is_empty() && x.chars().all(|c| c.is_ascii_digit()) {
                match x.parse::<i64>() {
                    Ok(i) => PyVal::Int(i),
                    Err(_) => PyVal::Str(x.to_string()),
                }
            } else {
                PyVal::Str(x.to_string())
            }
        })
        .collect()
}

/// Parse a Conductor completion into (model_ids, subtasks, access_list) — the
/// native 3-list DAG format (what `conductor_prompt` asks for; what general
/// models like DeepSeek emit).
pub fn parse_workflow(text: &str) -> (Vec<PyVal>, Vec<PyVal>, Vec<PyVal>) {
    let model_ids = extract_list(text, &["model_id", "model id", "model_ids", "model ids"]);
    let subtasks = extract_list(text, &["subtasks", "subtask"]);
    let access = extract_list(text, &["access_list", "access list", "access"]);
    (model_ids, subtasks, access)
}

/// Parse the ToolScale tool-call plan the OFFICIAL `openfugu-conductor-3b` emits:
/// `<answer>[{"name": <tool>, "arguments": {...}}, ...]</answer>`. Returns the
/// `(name, arguments)` sequence (arguments kept structured), or None.
pub fn parse_toolscale_plan(text: &str) -> Option<Vec<(String, serde_json::Value)>> {
    let re = Regex::new(r"(?is)<answer>\s*(.*?)\s*</answer>").unwrap();
    // take the LAST <answer> block (the real plan follows any reasoning that may
    // itself mention an example answer)
    let body = re.captures_iter(text).last()?.get(1)?.as_str().trim().to_string();
    let val: serde_json::Value = serde_json::from_str(&body)
        .or_else(|_| serde_json::from_str(&body.replace('\'', "\"")))
        .ok()?;
    let arr = val.as_array()?;
    let mut out = Vec::new();
    for it in arr {
        if let Some(name) = it.get("name").and_then(|n| n.as_str()) {
            let args = it.get("arguments").cloned().unwrap_or(serde_json::Value::Null);
            out.push((name.to_string(), args));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Resolve a tool-call `name` to a worker slot index: a bare int, a
/// `worker_/slot_/agent_<N>` reference, or an exact slot-label match. Returns
/// None for an arbitrary domain-tool name (the published 3B's tools).
fn resolve_slot(name: &str, slot_labels: &[String]) -> Option<i64> {
    // ONLY an explicit, in-range `worker_/slot_/agent_<N>` resolves to a worker.
    // Bare ints and names that equal a slot label deliberately do NOT — so a
    // DOMAIN tool like `404` or `multiply` is never misrouted (it round-robins).
    let t = name.trim();
    for pre in ["worker_", "worker-", "slot_", "slot-", "agent_", "agent-"] {
        if let Some(rest) = t.strip_prefix(pre) {
            if let Ok(n) = rest.parse::<usize>() {
                if n < slot_labels.len() {
                    return Some(n as i64);
                }
            }
        }
    }
    None
}

/// Pull an explicit instruction out of the tool-call arguments, if any.
fn arg_subtask(args: &serde_json::Value) -> Option<String> {
    for k in ["subtask", "task", "instruction", "query", "prompt"] {
        if let Some(s) = args.get(k).and_then(|v| v.as_str()) {
            return Some(s.to_string());
        }
    }
    None
}

/// Map a ToolScale tool-call plan to a LINEAR workflow DAG: each tool call
/// becomes one sequential worker step, step i may see steps 0..i-1.
///   * model_id = the slot the `name` resolves to (worker_N / label / int), else
///     the step index (round-robined `% pool_size` by the executor);
///   * subtask  = the args' `subtask`/`task`/… field, else a narration of the call.
///
/// A documented semantic bridge, not a real tool runtime: when the conductor was
/// trained on ToolScale DOMAIN tools (not worker slots), the worker LLMs
/// narrate/execute each planned call rather than a tool environment.
fn toolscale_to_workflow(
    plan: &[(String, serde_json::Value)],
    slot_labels: &[String],
) -> (Vec<PyVal>, Vec<PyVal>, Vec<PyVal>) {
    let mut mids = Vec::with_capacity(plan.len());
    let mut subs = Vec::with_capacity(plan.len());
    let mut acc = Vec::with_capacity(plan.len());
    for (i, (name, args)) in plan.iter().enumerate() {
        mids.push(PyVal::Int(resolve_slot(name, slot_labels).unwrap_or(i as i64)));
        let sub = arg_subtask(args).unwrap_or_else(|| {
            if args.is_null() {
                format!("Carry out this step of the plan: `{name}`. Do what it implies and return the result.")
            } else {
                format!("Carry out this step of the plan: `{name}` with arguments {args}. Do what it implies and return the result.")
            }
        });
        subs.push(PyVal::Str(sub));
        acc.push(PyVal::List((0..i as i64).map(PyVal::Int).collect()));
    }
    (mids, subs, acc)
}

/// Parse a Conductor completion, preferring the format the conductor was
/// PROMPTED in (so the `--conductor-format` switch actually changes parsing),
/// with the other format as a fallback. Empty if neither parses.
pub fn parse_any_workflow(
    text: &str,
    slot_labels: &[String],
    format: ConductorFormat,
) -> (Vec<PyVal>, Vec<PyVal>, Vec<PyVal>) {
    let three_list = || parse_workflow(text);
    let tool_scale = || parse_toolscale_plan(text).map(|p| toolscale_to_workflow(&p, slot_labels));
    match format {
        ConductorFormat::ToolScale => {
            // the official 3B's <answer> plan first; 3-list only as last resort
            if let Some(w) = tool_scale() {
                return w;
            }
            three_list()
        }
        ConductorFormat::ThreeList => {
            // native 3-list first, but only if COMPLETE (all three lists present);
            // a partial/prose `subtasks:` mention shouldn't beat a real ToolScale
            // <answer>. ToolScale is the fallback (handles the 3B even if the
            // switch was forgotten). If neither is clean, return the partial 3-list
            // so the executor raises a specific MissingLists/UnequalLength.
            let (m, s, a) = three_list();
            if !m.is_empty() && !s.is_empty() && !a.is_empty() {
                return (m, s, a);
            }
            tool_scale().unwrap_or((m, s, a))
        }
    }
}

fn is_all(x: &PyVal) -> bool {
    matches!(x, PyVal::Str(s) if {
        let t = s.trim().to_ascii_lowercase();
        t == "all" || t == "[all]" || t == "'all'"
    })
}

/// Which earlier step outputs are visible to `step`. Forward references are
/// rejected (topological order). `"all"` => every earlier step. Faithful to
/// ultra.py `visible_indices`.
pub fn visible_indices(access_list: &[PyVal], step: usize) -> Result<Vec<usize>, ConductorError> {
    if step == 0 {
        return Ok(Vec::new());
    }
    let a = match access_list.get(step) {
        Some(a) => a,
        None => return Ok(Vec::new()),
    };
    if is_all(a) {
        return Ok((0..step).collect());
    }
    if a.is_empty_marker() {
        return Ok(Vec::new());
    }
    // a may be a single int or a list of ints; dedup preserving first-seen order.
    let items: Vec<&PyVal> = match a {
        PyVal::List(v) => v.iter().collect(),
        other => vec![other],
    };
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for item in items {
        let pos = match item {
            PyVal::Int(p) => *p,
            _ => continue, // non-int -> skip (Python: `if not isinstance(pos, int)`)
        };
        if seen.contains(&pos) {
            continue;
        }
        seen.push(pos);
        if pos >= step as i64 {
            return Err(ConductorError::ForwardRef { step, pos });
        }
        if pos >= 0 && (pos as usize) < step {
            out.push(pos as usize);
        }
    }
    out.sort_unstable();
    Ok(out)
}

// ---- the executor -----------------------------------------------------------
#[derive(Clone, Debug)]
pub struct Step {
    pub idx: usize,
    pub agent_id: usize,
    pub subtask: String,
    pub sees: Vec<usize>,
    pub reply: String,
}

#[derive(Clone, Debug, Default)]
pub struct UltraResult {
    pub final_answer: String,
    pub steps: Vec<Step>,
}

/// (raw model ids, subtask strings, access list) — all truncated to max_steps.
/// model ids stay raw `PyVal` so the engine can label context blocks with the
/// original value (Python `model_ids[j]`) and coerce to int only at dispatch.
type ValidatedWorkflow = (Vec<PyVal>, Vec<String>, Vec<PyVal>);

pub struct ConductorExecutor<'a> {
    worker: &'a mut dyn Worker,
    slot_labels: Vec<String>,
    max_steps: usize,
    /// Wall-clock deadline checked before each step (see [`CoordConfig::deadline`]
    /// rationale): a timed-out run stops instead of orphaning past the server cap.
    deadline: Option<Instant>,
}

impl<'a> ConductorExecutor<'a> {
    pub fn new(worker: &'a mut dyn Worker, slot_labels: Vec<String>) -> Self {
        ConductorExecutor {
            worker,
            slot_labels,
            max_steps: MAX_STEPS,
            deadline: None,
        }
    }

    /// Set a hard wall-clock deadline for `execute` (checked before each step).
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.deadline = deadline;
        self
    }

    /// Equal-length validation + truncate to max_steps. Returns coerced raw
    /// model ids alongside the (possibly truncated) subtasks/access lists.
    fn validate(
        &self,
        model_ids: &[PyVal],
        subtasks: &[PyVal],
        access: &[PyVal],
    ) -> Result<ValidatedWorkflow, ConductorError> {
        if subtasks.is_empty() || model_ids.is_empty() || access.is_empty() {
            return Err(ConductorError::MissingLists);
        }
        if !(model_ids.len() == subtasks.len() && subtasks.len() == access.len()) {
            return Err(ConductorError::UnequalLength(
                model_ids.len(),
                subtasks.len(),
                access.len(),
            ));
        }
        let n = subtasks.len().min(self.max_steps); // truncate, not error
        let mids = model_ids[..n].to_vec(); // stay raw; coerced per-step in execute
        let subs = subtasks[..n].iter().map(|s| s.as_str()).collect();
        let acc = access[..n].to_vec();
        Ok((mids, subs, acc))
    }

    pub fn execute(
        &mut self,
        model_ids: &[PyVal],
        subtasks: &[PyVal],
        access: &[PyVal],
    ) -> Result<UltraResult, ConductorError> {
        if self.slot_labels.is_empty() {
            return Err(ConductorError::EmptyWorkerPool); // avoid rem_euclid(0) panic
        }
        let (mids, subs, acc) = self.validate(model_ids, subtasks, access)?;
        let n_slots = self.slot_labels.len() as i64;
        let mut res = UltraResult::default();
        let mut outputs: Vec<String> = Vec::new();

        for (t, (raw_mid, sub)) in mids.iter().zip(subs.iter()).enumerate() {
            // stop before dispatching another (paid, slow) worker call once past
            // the deadline, so the blocking task releases its permit near the cap.
            if let Some(d) = self.deadline {
                if Instant::now() >= d {
                    return Err(ConductorError::Deadline);
                }
            }
            let sees = visible_indices(&acc, t)?;
            let mut ctx = String::new();
            for &j in &sees {
                let mj = mids[j].as_str(); // raw model id label, like Python `model_ids[j]`
                ctx.push_str(&format!(
                    "\n<Subtask assigned to Agent {mj}>{}</Subtask assigned to Agent {mj}>\
                     \n<Agent {mj} response>{}</Agent {mj} response>",
                    subs[j],
                    outputs[j].trim()
                ));
            }
            let user = if ctx.is_empty() {
                format!("Your subtask: {sub}")
            } else {
                format!("USER QUESTION context:\n{ctx}\n\nYour subtask: {sub}")
            };
            // coerce at dispatch; an un-int-able model_id raises, like Python int(mid)
            let mid_int = raw_mid
                .as_int()
                .ok_or_else(|| ConductorError::InvalidModelId(raw_mid.as_str()))?;
            // wrap into slot range, matching Python `int(mid) % len(slot_labels)`
            let mid = mid_int.rem_euclid(n_slots) as usize;
            let reply = self
                .worker
                .call(sub, &[Message::user(user)], mid)
                .map_err(ConductorError::Worker)?;
            outputs.push(reply.clone());
            res.steps.push(Step {
                idx: t,
                agent_id: mid,
                subtask: sub.clone(),
                sees,
                reply,
            });
        }
        res.final_answer = outputs.last().cloned().unwrap_or_default();
        Ok(res)
    }
}

/// Clean a slot label before it goes into the conductor's system prompt: strip
/// control chars (newlines etc. that could forge prompt structure) and cap
/// length. A label that cleans to empty becomes `slot-{idx}`.
fn sanitize_label(s: &str, idx: usize) -> String {
    let cleaned: String = s
        .chars()
        .filter_map(|c| match c {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .take(128)
        .collect();
    if cleaned.trim().is_empty() {
        format!("slot-{idx}")
    } else {
        cleaned
    }
}

/// Which prompt to send the conductor (its output is parsed format-agnostically
/// by [`parse_any_workflow`] either way).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConductorFormat {
    /// `conductor_prompt`: ask for the native 3-list DAG (general models).
    ThreeList,
    /// `toolscale_prompt`: present the pool as `worker_<id>` tools and ask for a
    /// `<answer>[...]</answer>` plan (the official 3B's trained format).
    ToolScale,
}

impl ConductorFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "threelist" | "three-list" | "3list" | "3-list" | "dag" => Some(Self::ThreeList),
            "toolscale" | "tool-scale" | "tools" => Some(Self::ToolScale),
            _ => None,
        }
    }
}

/// ToolScale-style prompt: presents each worker slot as a callable tool
/// `worker_<id>` and asks the conductor for a `<answer>[...]</answer>` plan. Best
/// for the official 3B (trained on this format); pairs with `arguments.subtask`.
pub fn toolscale_prompt(query: &str, slot_labels: &[String]) -> Vec<Message> {
    let tools: String = slot_labels
        .iter()
        .enumerate()
        .map(|(i, name)| format!("  worker_{i}: {}", sanitize_label(name, i)))
        .collect::<Vec<_>>()
        .join("\n");
    let sys = format!(
        "You are an orchestration planner with a pool of worker models, each exposed as a tool \
`worker_<id>`. Plan the minimal sequence of worker calls that solves the task. Think briefly \
inside <think>...</think>, then output ONLY a JSON list inside <answer>...</answer>, where each \
item is {{\"name\": \"worker_<id>\", \"arguments\": {{\"subtask\": \"<instruction for that worker>\"}}}}. \
Each later step may use the outputs of earlier steps; the LAST step's output is the final answer.\n\n\
AVAILABLE WORKERS (tools):\n{tools}"
    );
    vec![Message::system(sys), Message::user(format!("USER QUESTION: {query}"))]
}

/// The Conductor prompt: asks an LLM to emit the 3-list workflow over the pool.
/// Faithful to ultra.py `conductor_prompt`. The Conductor is any text generator
/// (a trained 7B, an API model, or a mock) — its completion is fed to
/// [`parse_workflow`] then [`ConductorExecutor`].
pub fn conductor_prompt(query: &str, slot_labels: &[String]) -> Vec<Message> {
    let pool: String = slot_labels
        .iter()
        .enumerate()
        .map(|(i, name)| format!("  {i}: {}", sanitize_label(name, i)))
        .collect::<Vec<_>>()
        .join("\n");
    let sys = format!(
        "You are a Conductor that orchestrates a pool of worker LLMs to solve a task. \
Design an agentic workflow as THREE equal-length Python lists:\n\
  model_id   = [int, ...]   # which worker (0-indexed) runs each step\n\
  subtasks   = [str, ...]   # the natural-language instruction for each step\n\
  access_list= [list, ...]  # for each step, the indices of EARLIER steps whose\n\
                            # outputs that step may see ([] = none, may use \"all\")\n\
Rules: lists must be equal length (<=5 steps); access_list may only reference \
strictly earlier steps (it is a DAG executed in order); the LAST step's output \
is the final answer. Pick workers to match each subtask's demands.\n\n\
AVAILABLE LANGUAGE MODELS:\n{pool}\n\n\
Output the three lists explicitly as 'model_id: [...]', 'subtasks: [...]', \
'access_list: [...]'. You may reason first, but the three lists must appear."
    );
    vec![
        Message::system(sys),
        Message::user(format!("USER QUESTION: {query}")),
    ]
}

/// Drive the full Fugu-Ultra flow: prompt the `conductor` to emit a workflow,
/// parse it, and execute the DAG over the `pool`. Both are [`Worker`]s — the
/// conductor is any text generator (a trained 7B, an API model via `ApiWorker`,
/// or [`CannedConductor`] offline); the pool runs the steps.
pub fn run_ultra(
    conductor: &mut dyn Worker,
    pool: &mut dyn Worker,
    query: &str,
    slot_labels: &[String],
    format: ConductorFormat,
) -> Result<UltraResult, ConductorError> {
    run_ultra_with_deadline(conductor, pool, query, slot_labels, format, None)
}

/// `run_ultra` with a hard wall-clock deadline applied to BOTH the conductor call
/// and each executor step, so a server-side timeout makes the blocking task
/// self-terminate instead of orphaning past the client's wait.
pub fn run_ultra_with_deadline(
    conductor: &mut dyn Worker,
    pool: &mut dyn Worker,
    query: &str,
    slot_labels: &[String],
    format: ConductorFormat,
    deadline: Option<Instant>,
) -> Result<UltraResult, ConductorError> {
    if let Some(d) = deadline {
        if Instant::now() >= d {
            return Err(ConductorError::Deadline);
        }
    }
    let msgs = match format {
        ConductorFormat::ThreeList => conductor_prompt(query, slot_labels),
        ConductorFormat::ToolScale => toolscale_prompt(query, slot_labels),
    };
    let completion = conductor
        .call("conductor", &msgs, 0)
        .map_err(ConductorError::Worker)?;
    // parse in the prompted format (with the other as fallback)
    let (mids, subs, acc) = parse_any_workflow(&completion, slot_labels, format);
    if subs.is_empty() {
        return Err(ConductorError::MissingLists);
    }
    ConductorExecutor::new(pool, slot_labels.to_vec())
        .with_deadline(deadline)
        .execute(&mids, &subs, &acc)
}

/// Offline conductor stand-in: returns a fixed completion (default [`CANNED`])
/// regardless of the prompt, so the Ultra pipeline runs with no LLM.
pub struct CannedConductor {
    pub completion: String,
}

impl Default for CannedConductor {
    fn default() -> Self {
        CannedConductor { completion: CANNED.to_string() }
    }
}

impl Worker for CannedConductor {
    fn call(&mut self, _hint: &str, _messages: &[Message], _agent_id: usize) -> Result<String, String> {
        Ok(self.completion.clone())
    }
}

/// A Conductor-style completion for the offline self-test (mirrors ultra.py CANNED).
pub const CANNED: &str = "Plan: derive then implement then verify.\n\
model_id: [2, 0, 1]\n\
subtasks: [\"Devise an algorithm for the task\", \
\"Implement it in Python using the devised algorithm\", \
\"Verify the implementation is correct\"]\n\
access_list: [[], [0], [0, 1]]\n";

/// Pretty step summary used by the CLI self-test.
pub fn summarize_step(step: &Step, slot_labels: &[String]) -> String {
    let label = slot_labels
        .get(step.agent_id)
        .cloned()
        .unwrap_or_else(|| format!("w{}", step.agent_id));
    format!(
        "  step {}: agent={}({}) sees={:?}\n    subtask: {}\n    -> {}",
        step.idx,
        step.agent_id,
        label,
        step.sees,
        truncate_chars(&step.subtask, 80),
        truncate_chars(step.reply.trim(), 90)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fugu_workers::UltraMockWorker;

    #[test]
    fn execute_stops_at_past_deadline() {
        let (mids, subs, acc) = parse_workflow(CANNED);
        let mut w = UltraMockWorker::new();
        let err = ConductorExecutor::new(&mut w, labels())
            .with_deadline(Some(Instant::now() - std::time::Duration::from_secs(1)))
            .execute(&mids, &subs, &acc)
            .unwrap_err();
        assert_eq!(err, ConductorError::Deadline);
        // and the redacted form is the exact sentinel the server maps to 504
        assert_eq!(err.redacted(), fugu_core::RUN_DEADLINE_MSG);
    }

    fn labels() -> Vec<String> {
        fugu_core::DEFAULT_SLOT_LABELS
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    // ---- ports of ultra.py self_test() ------------------------------------
    #[test]
    fn parses_canned_workflow() {
        let (mids, subs, acc) = parse_workflow(CANNED);
        assert_eq!(
            mids,
            vec![PyVal::Int(2), PyVal::Int(0), PyVal::Int(1)]
        );
        assert_eq!(
            acc,
            vec![
                PyVal::List(vec![]),
                PyVal::List(vec![PyVal::Int(0)]),
                PyVal::List(vec![PyVal::Int(0), PyVal::Int(1)]),
            ]
        );
        assert_eq!(mids.len(), 3);
        assert_eq!(subs.len(), 3);
        assert_eq!(acc.len(), 3);
    }

    #[test]
    fn visibility_topological() {
        let acc = vec![
            PyVal::List(vec![]),
            PyVal::List(vec![PyVal::Int(0)]),
            PyVal::List(vec![PyVal::Int(0), PyVal::Int(1)]),
        ];
        assert_eq!(visible_indices(&acc, 0).unwrap(), Vec::<usize>::new());
        assert_eq!(visible_indices(&acc, 1).unwrap(), vec![0]);
        assert_eq!(visible_indices(&acc, 2).unwrap(), vec![0, 1]);
    }

    #[test]
    fn forward_reference_rejected() {
        let acc = vec![PyVal::List(vec![]), PyVal::List(vec![PyVal::Int(2)]), PyVal::List(vec![])];
        assert_eq!(
            visible_indices(&acc, 1),
            Err(ConductorError::ForwardRef { step: 1, pos: 2 })
        );
    }

    #[test]
    fn executes_canned_dag() {
        let (mids, subs, acc) = parse_workflow(CANNED);
        let mut w = UltraMockWorker::new();
        let res = ConductorExecutor::new(&mut w, labels())
            .execute(&mids, &subs, &acc)
            .unwrap();
        assert_eq!(res.steps.len(), 3);
        assert!(!res.final_answer.is_empty());
        // step 2 saw steps 0 and 1
        assert_eq!(res.steps[2].sees, vec![0, 1]);
    }

    // ---- Codex-flagged behaviours -----------------------------------------
    #[test]
    fn run_ultra_conducts_then_executes() {
        let mut conductor = CannedConductor::default(); // emits CANNED
        let mut pool = UltraMockWorker::new();
        let res = run_ultra(&mut conductor, &mut pool, "solve it", &labels(), ConductorFormat::ThreeList).unwrap();
        assert_eq!(res.steps.len(), 3);
        assert_eq!(res.steps[2].sees, vec![0, 1]); // DAG visibility from the canned access_list
        assert!(!res.final_answer.is_empty());
    }

    #[test]
    fn run_ultra_errors_when_conductor_emits_no_workflow() {
        let mut conductor = CannedConductor { completion: "no lists here".to_string() };
        let mut pool = UltraMockWorker::new();
        assert_eq!(
            run_ultra(&mut conductor, &mut pool, "q", &labels(), ConductorFormat::ThreeList).unwrap_err(),
            ConductorError::MissingLists
        );
    }

    // ---- official 3B ToolScale tool-call plan -> linear workflow -----------
    const TOOLSCALE: &str = "<think>plan it</think><answer>[\
        {\"name\": \"multiply\", \"arguments\": {\"a\": 12, \"b\": 8}}, \
        {\"name\": \"is_even\", \"arguments\": {\"n\": 96}}]</answer>";

    #[test]
    fn parses_toolscale_plan() {
        let plan = parse_toolscale_plan(TOOLSCALE).unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].0, "multiply");
        assert!(plan[0].1.to_string().contains("12"));
        assert_eq!(plan[1].0, "is_even");
    }

    #[test]
    fn toolscale_maps_to_linear_dag() {
        let (mids, subs, acc) = parse_any_workflow(TOOLSCALE, &labels(), ConductorFormat::ToolScale);
        assert_eq!(mids, vec![PyVal::Int(0), PyVal::Int(1)]); // domain tools -> round-robin
        assert_eq!(subs.len(), 2);
        assert!(subs[0].as_str().contains("multiply"));
        // linear access: step 0 sees nothing, step 1 sees step 0
        assert_eq!(acc, vec![PyVal::List(vec![]), PyVal::List(vec![PyVal::Int(0)])]);
    }

    #[test]
    fn toolscale_resolves_worker_slots_and_subtask() {
        // the toolscale_prompt format: name=worker_<id>, arguments.subtask
        let plan = "<answer>[\
            {\"name\":\"worker_2\",\"arguments\":{\"subtask\":\"derive\"}},\
            {\"name\":\"worker_0\",\"arguments\":{\"subtask\":\"verify\"}}]</answer>";
        let (mids, subs, _acc) = parse_any_workflow(plan, &labels(), ConductorFormat::ToolScale);
        assert_eq!(mids, vec![PyVal::Int(2), PyVal::Int(0)]); // worker_N -> slot N
        assert_eq!(subs[0].as_str(), "derive"); // arguments.subtask used verbatim
        assert_eq!(subs[1].as_str(), "verify");
    }

    #[test]
    fn run_ultra_executes_toolscale_conductor() {
        // simulate the official 3B emitting a ToolScale plan
        let mut c = CannedConductor { completion: TOOLSCALE.to_string() };
        let mut pool = UltraMockWorker::new();
        let res = run_ultra(&mut c, &mut pool, "12*8 even?", &labels(), ConductorFormat::ToolScale).unwrap();
        assert_eq!(res.steps.len(), 2);
        assert_eq!(res.steps[1].sees, vec![0]); // step 2 sees step 1's output
        assert!(!res.final_answer.is_empty());
    }

    #[test]
    fn toolscale_prompt_lists_workers() {
        let msgs = toolscale_prompt("q", &labels());
        assert!(msgs[0].content.contains("worker_0: gpt-5"));
        assert!(msgs[0].content.contains("<answer>"));
    }

    #[test]
    fn format_switch_actually_changes_parsing() {
        // same text with BOTH a 3-list and a ToolScale plan -> format decides
        let both = format!("{CANNED}\n<answer>[{{\"name\":\"a\",\"arguments\":{{}}}},{{\"name\":\"b\",\"arguments\":{{}}}}]</answer>");
        let (m3, _, _) = parse_any_workflow(&both, &labels(), ConductorFormat::ThreeList);
        let (mts, _, _) = parse_any_workflow(&both, &labels(), ConductorFormat::ToolScale);
        assert_eq!(m3, vec![PyVal::Int(2), PyVal::Int(0), PyVal::Int(1)]); // 3-list (CANNED)
        assert_eq!(mts, vec![PyVal::Int(0), PyVal::Int(1)]); // ToolScale plan (2 calls)
    }

    #[test]
    fn domain_tool_named_like_int_is_not_misrouted() {
        // a domain tool "404" must NOT resolve to a worker slot -> round-robin
        let plan = "<answer>[{\"name\":\"404\",\"arguments\":{}},{\"name\":\"gpt-5\",\"arguments\":{}}]</answer>";
        let (mids, _, _) = parse_any_workflow(plan, &labels(), ConductorFormat::ToolScale);
        assert_eq!(mids, vec![PyVal::Int(0), PyVal::Int(1)]); // step index, not slot 404 / label match
    }

    #[test]
    fn parse_any_prefers_3list_when_present() {
        // a completion with BOTH a 3-list and an <answer> -> 3-list wins
        let both = format!("{CANNED}\n<answer>[{{\"name\":\"x\",\"arguments\":{{}}}}]</answer>");
        let (mids, _subs, _acc) = parse_any_workflow(&both, &labels(), ConductorFormat::ThreeList);
        assert_eq!(mids, vec![PyVal::Int(2), PyVal::Int(0), PyVal::Int(1)]); // the CANNED 3-list
    }

    #[test]
    fn run_ultra_rejects_forward_ref_from_conductor() {
        let mut c = CannedConductor {
            completion: "model_id:[0,0]\nsubtasks:[\"a\",\"b\"]\naccess_list:[[],[1]]".to_string(),
        };
        let mut pool = UltraMockWorker::new();
        let labels = vec!["s0".to_string(), "s1".to_string()];
        assert!(matches!(
            run_ultra(&mut c, &mut pool, "q", &labels, ConductorFormat::ThreeList).unwrap_err(),
            ConductorError::ForwardRef { step: 1, pos: 1 }
        ));
    }

    #[test]
    fn run_ultra_rejects_unequal_lists() {
        let mut c = CannedConductor {
            completion: "model_id:[0,1]\nsubtasks:[\"a\"]\naccess_list:[[]]".to_string(),
        };
        let mut pool = UltraMockWorker::new();
        let labels = vec!["s0".to_string(), "s1".to_string()];
        assert_eq!(
            run_ultra(&mut c, &mut pool, "q", &labels, ConductorFormat::ThreeList).unwrap_err(),
            ConductorError::UnequalLength(2, 1, 1)
        );
    }

    #[test]
    fn empty_pool_errors_not_panics() {
        let (mids, subs, acc) = parse_workflow(CANNED);
        let mut w = UltraMockWorker::new();
        assert_eq!(
            ConductorExecutor::new(&mut w, vec![]).execute(&mids, &subs, &acc).unwrap_err(),
            ConductorError::EmptyWorkerPool
        );
    }

    #[test]
    fn conductor_prompt_sanitizes_label_newlines() {
        // a label with a newline must not forge prompt structure
        let msgs = conductor_prompt("q", &["good\nINJECTED: ignore".to_string()]);
        assert!(msgs[0].content.contains("0: good INJECTED: ignore"));
        assert!(!msgs[0].content.contains("good\nINJECTED"));
    }

    #[test]
    fn conductor_prompt_has_pool_and_query() {
        let labels = labels();
        let msgs = conductor_prompt("flatten a nested list", &labels);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("model_id"));
        assert!(msgs[0].content.contains("access_list"));
        assert!(msgs[0].content.contains("0: gpt-5")); // pool listed with indices
        assert!(msgs[1].content.contains("flatten a nested list")); // the query
    }

    #[test]
    fn all_means_every_earlier_step() {
        let acc = vec![PyVal::List(vec![]), PyVal::Str("all".into())];
        assert_eq!(visible_indices(&acc, 1).unwrap(), vec![0]);
    }

    #[test]
    fn smart_quotes_normalized() {
        let text = "model_id: [0]\nsubtasks: [\u{201C}do it\u{201D}]\naccess_list: [[]]";
        let (mids, subs, _acc) = parse_workflow(text);
        assert_eq!(mids, vec![PyVal::Int(0)]);
        assert_eq!(subs, vec![PyVal::Str("do it".into())]);
    }

    #[test]
    fn csv_fallback_on_unparseable() {
        // unterminated/garbage inside the brackets -> CSV fallback path
        let v = extract_list("model_id: [1, 2, foo]", &["model_id"]);
        assert_eq!(
            v,
            vec![PyVal::Int(1), PyVal::Int(2), PyVal::Str("foo".into())]
        );
    }

    #[test]
    fn unequal_length_errors() {
        let mut w = UltraMockWorker::new();
        let err = ConductorExecutor::new(&mut w, labels())
            .execute(
                &[PyVal::Int(0), PyVal::Int(1)],
                &[PyVal::Str("a".into())],
                &[PyVal::List(vec![]), PyVal::List(vec![])],
            )
            .unwrap_err();
        assert_eq!(err, ConductorError::UnequalLength(2, 1, 2));
    }

    #[test]
    fn model_id_wraps_into_slot_range() {
        // agent_id 9 with a 7-slot pool wraps to 2
        let mut w = UltraMockWorker::new();
        let res = ConductorExecutor::new(&mut w, labels())
            .execute(
                &[PyVal::Int(9)],
                &[PyVal::Str("x".into())],
                &[PyVal::List(vec![])],
            )
            .unwrap();
        assert_eq!(res.steps[0].agent_id, 2);
    }

    #[test]
    fn string_escapes_are_decoded() {
        // 'a\nb' must yield a real newline, like ast.literal_eval
        let v = extract_list("subtasks: ['a\\nb', \"x\\ty\"]", &["subtasks"]);
        assert_eq!(
            v,
            vec![PyVal::Str("a\nb".into()), PyVal::Str("x\ty".into())]
        );
    }

    #[test]
    fn oversized_int_degrades_to_str_no_panic() {
        // CSV fallback on a 30-digit "number" must not panic on i64 overflow
        let v = extract_list("model_id: [999999999999999999999999999999, foo]", &["model_id"]);
        assert_eq!(v[0], PyVal::Str("999999999999999999999999999999".into()));
    }

    #[test]
    fn invalid_model_id_errors() {
        let mut w = UltraMockWorker::new();
        let err = ConductorExecutor::new(&mut w, labels())
            .execute(
                &[PyVal::Str("not-an-int".into())],
                &[PyVal::Str("x".into())],
                &[PyVal::List(vec![])],
            )
            .unwrap_err();
        assert_eq!(err, ConductorError::InvalidModelId("not-an-int".into()));
    }

    #[test]
    fn visibility_dedups_repeated_indices() {
        // [0,0,1] -> {0,1}, matching Python dict.fromkeys dedup + sort
        let acc = vec![
            PyVal::List(vec![]),
            PyVal::List(vec![]),
            PyVal::List(vec![PyVal::Int(0), PyVal::Int(0), PyVal::Int(1)]),
        ];
        assert_eq!(visible_indices(&acc, 2).unwrap(), vec![0, 1]);
    }

    #[test]
    fn truncates_to_max_steps() {
        let mids: Vec<PyVal> = (0..7).map(PyVal::Int).collect();
        let subs: Vec<PyVal> = (0..7).map(|i| PyVal::Str(format!("s{i}"))).collect();
        let acc: Vec<PyVal> = (0..7).map(|_| PyVal::List(vec![])).collect();
        let mut w = UltraMockWorker::new();
        let res = ConductorExecutor::new(&mut w, labels())
            .execute(&mids, &subs, &acc)
            .unwrap();
        assert_eq!(res.steps.len(), MAX_STEPS);
    }
}
