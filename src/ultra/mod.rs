//! Fugu-Ultra — Conductor workflow DAG executor.
//!
//! Where the TRINITY [`Conductor`](crate::conductor) re-routes every step
//! through a tiny router, Fugu-Ultra takes the **Conductor line**: a planner
//! (originally a 7B LM) emits a *workflow* as three equal-length lists —
//!
//! ```text
//!   model_ids   = [ 0,   1,     2   ]   // which worker slot runs each step
//!   subtasks    = ["A", "B",   "C"  ]   // the instruction for each step
//!   access_list = [ [], [0],  [0,1] ]   // earlier steps each step may read
//! ```
//!
//! Together these form a DAG: an edge `j → i` exists whenever `j ∈
//! access_list[i]`. The [`DagExecutor`] runs the steps in topological order,
//! injecting the replies of visible predecessors into each step's prompt, and
//! returns the final (sink) step's reply.
//!
//! A [`LocalConductor`] provides a dependency-free planner so the whole
//! Conductor line — plan → execute — can run end-to-end against a local
//! [`WorkerPool`](crate::workers::WorkerPool) without a real 7B model.

use std::sync::Arc;

use tracing::{debug, info, warn};

use crate::error::{FuguError, Result};
use crate::prompts::CONDUCTOR_SYSTEM_PROMPT;
use crate::types::{AgentRole, Message, UltraResult, WorkerId, WorkflowDescriptor, WorkflowStep};
use crate::workers::WorkerPool;

// ---------------------------------------------------------------------------
// Workflow parsing
// ---------------------------------------------------------------------------

/// Upstream Conductor workflows are capped at five authored steps.
pub const MAX_WORKFLOW_STEPS: usize = 5;

const MODEL_ID_LABELS: &[&str] = &["model_ids", "model id", "model ids", "model_id"];
const SUBTASK_LABELS: &[&str] = &["subtasks", "subtask"];
const ACCESS_LABELS: &[&str] = &["access_list", "access list", "access"];

/// Parse a Conductor's output into a [`WorkflowDescriptor`].
///
/// Accepts any of the formats emitted by upstream OpenFugu:
///
/// - a raw JSON object anywhere in `text`;
/// - the default Python-list DSL (`model_id: [...]`, `subtasks: [...]`,
///   `access_list: [...]`), including single/smart quotes and unquoted CSV
///   fallback values;
/// - the legacy tag-based representation with `<model_ids>`, `<subtasks>`, and
///   `<access_list>` blocks.
///
/// `access_list` may use `"all"` for all earlier steps. Workflows longer than
/// [`MAX_WORKFLOW_STEPS`] are truncated in lock-step before validation.
pub fn parse_workflow(text: &str) -> Result<WorkflowDescriptor> {
    let normalized = normalize_smart_quotes(text);
    let mut failures = Vec::new();

    if let Some(obj) = extract_json_object(&normalized) {
        match parse_json_workflow(&obj).and_then(normalize_workflow) {
            Ok(wf) => return Ok(wf),
            Err(error) => failures.push(format!("JSON: {error}")),
        }
    }

    match parse_python_workflow(&normalized).and_then(normalize_workflow) {
        Ok(wf) => return Ok(wf),
        Err(error) => failures.push(format!("Python-list DSL: {error}")),
    }

    match parse_tagged_workflow(&normalized).and_then(normalize_workflow) {
        Ok(wf) => return Ok(wf),
        Err(error) => failures.push(format!("tagged: {error}")),
    }

    Err(FuguError::Conductor(format!(
        "could not parse Conductor workflow ({})",
        failures.join("; ")
    )))
}

/// Validate that a workflow's three lists are equal length and that every
/// `access_list` dependency points strictly to an earlier authored step.
pub fn validate_workflow(wf: &WorkflowDescriptor) -> Result<()> {
    let n = wf.model_ids.len();
    if n == 0 {
        return Err(FuguError::Conductor("workflow has no steps".into()));
    }
    if wf.subtasks.len() != n || wf.access_list.len() != n {
        return Err(FuguError::Conductor(format!(
            "workflow lists have unequal length: model_ids={}, subtasks={}, access_list={}",
            n,
            wf.subtasks.len(),
            wf.access_list.len()
        )));
    }
    if n > MAX_WORKFLOW_STEPS {
        return Err(FuguError::Conductor(format!(
            "workflow has {n} steps, exceeding the maximum of {MAX_WORKFLOW_STEPS}"
        )));
    }
    for (i, deps) in wf.access_list.iter().enumerate() {
        for &j in deps {
            if j >= i {
                return Err(FuguError::Conductor(format!(
                    "step {i} references step {j}; access_list may only reference earlier steps"
                )));
            }
        }
    }
    Ok(())
}

/// Keep the three workflow lists aligned, apply the upstream five-step cap,
/// and enforce the executor invariants.
fn normalize_workflow(mut wf: WorkflowDescriptor) -> Result<WorkflowDescriptor> {
    let n = wf.model_ids.len();
    if wf.subtasks.len() != n || wf.access_list.len() != n {
        return Err(FuguError::Conductor(format!(
            "workflow lists have unequal length: model_ids={}, subtasks={}, access_list={}",
            n,
            wf.subtasks.len(),
            wf.access_list.len()
        )));
    }
    if n > MAX_WORKFLOW_STEPS {
        wf.model_ids.truncate(MAX_WORKFLOW_STEPS);
        wf.subtasks.truncate(MAX_WORKFLOW_STEPS);
        wf.access_list.truncate(MAX_WORKFLOW_STEPS);
    }
    validate_workflow(&wf)?;
    Ok(wf)
}

#[derive(serde::Deserialize)]
struct JsonWorkflow {
    #[serde(alias = "model_id", alias = "model id", alias = "model ids")]
    model_ids: Vec<usize>,
    #[serde(alias = "subtask")]
    subtasks: Vec<String>,
    #[serde(alias = "access", alias = "access list")]
    access_list: Vec<JsonAccess>,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum JsonAccess {
    Indices(Vec<usize>),
    Keyword(String),
    Index(usize),
}

fn parse_json_workflow(text: &str) -> Result<WorkflowDescriptor> {
    let parsed: JsonWorkflow = serde_json::from_str(text)
        .map_err(|e| FuguError::Conductor(format!("invalid workflow JSON: {e}")))?;
    let access_list = parsed
        .access_list
        .into_iter()
        .enumerate()
        .map(|(step, entry)| match entry {
            JsonAccess::Indices(mut indices) => {
                indices.sort_unstable();
                indices.dedup();
                Ok(indices)
            }
            JsonAccess::Keyword(keyword) if keyword.trim().eq_ignore_ascii_case("all") => {
                Ok((0..step).collect())
            }
            JsonAccess::Keyword(keyword) => Err(FuguError::Conductor(format!(
                "bad access_list entry at step {step}: {keyword:?}"
            ))),
            JsonAccess::Index(index) => Ok(vec![index]),
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(WorkflowDescriptor {
        model_ids: parsed.model_ids,
        subtasks: parsed.subtasks,
        access_list,
    })
}

/// Parse the three labelled Python lists emitted by the upstream Conductor.
fn parse_python_workflow(text: &str) -> Result<WorkflowDescriptor> {
    let model_ids = parse_usize_list(
        extract_labeled_list(text, MODEL_ID_LABELS)
            .ok_or_else(|| FuguError::Conductor("missing model_id/model_ids list".to_string()))?,
        "model_id",
    )?;
    let subtasks = parse_string_list(
        extract_labeled_list(text, SUBTASK_LABELS)
            .ok_or_else(|| FuguError::Conductor("missing subtasks list".to_string()))?,
    )?;
    let access_list = parse_access_list(
        extract_labeled_list(text, ACCESS_LABELS)
            .ok_or_else(|| FuguError::Conductor("missing access_list".to_string()))?,
    )?;

    Ok(WorkflowDescriptor {
        model_ids,
        subtasks,
        access_list,
    })
}

/// Locate `label: [...]` / `label = [...]` and return the balanced list.
fn extract_labeled_list<'a>(text: &'a str, labels: &[&str]) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    let mut candidates = Vec::new();

    for label in labels {
        let mut offset = 0usize;
        while let Some(relative) = lower[offset..].find(label) {
            let start = offset + relative;
            let end = start + label.len();
            let before_ok = start == 0 || !is_identifier_byte(lower.as_bytes()[start - 1]);
            let after_ok = end == lower.len() || !is_identifier_byte(lower.as_bytes()[end]);
            if before_ok && after_ok {
                let mut cursor = end;
                while lower
                    .as_bytes()
                    .get(cursor)
                    .is_some_and(u8::is_ascii_whitespace)
                {
                    cursor += 1;
                }
                if matches!(lower.as_bytes().get(cursor), Some(b':') | Some(b'=')) {
                    cursor += 1;
                    while lower
                        .as_bytes()
                        .get(cursor)
                        .is_some_and(u8::is_ascii_whitespace)
                    {
                        cursor += 1;
                    }
                    if lower.as_bytes().get(cursor) == Some(&b'[') {
                        candidates.push((start, cursor));
                    }
                }
            }
            offset = end;
        }
    }

    candidates.sort_unstable();
    candidates
        .into_iter()
        .find_map(|(_, list_start)| extract_balanced_list(text, list_start))
}

fn is_identifier_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Return one balanced square-bracket expression, respecting quoted strings.
fn extract_balanced_list(text: &str, start: usize) -> Option<&str> {
    if text.as_bytes().get(start) != Some(&b'[') {
        return None;
    }
    let mut depth = 0usize;
    let mut quote = None;
    let mut escaped = false;

    for (relative, ch) in text[start..].char_indices() {
        if let Some(delimiter) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == delimiter {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '[' => depth += 1,
            ']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let end = start + relative + ch.len_utf8();
                    return Some(&text[start..end]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_usize_list(raw: &str, field: &str) -> Result<Vec<usize>> {
    let body = list_body(raw)?;
    split_top_level_items(body)?
        .into_iter()
        .map(|item| {
            unquote(item)
                .trim()
                .parse::<usize>()
                .map_err(|e| FuguError::Conductor(format!("bad {field} value {item:?}: {e}")))
        })
        .collect()
}

fn parse_string_list(raw: &str) -> Result<Vec<String>> {
    let body = list_body(raw)?;
    let items = split_top_level_items(body)?;

    // A few prompted models omit commas and emit one dash-prefixed item per
    // line. Preserve that useful CSV fallback instead of treating it as one
    // giant subtask.
    if items.len() == 1 && !is_quoted(items[0]) && items[0].contains('\n') {
        let lines: Vec<String> = items[0]
            .lines()
            .map(|line| line.trim().trim_start_matches('-').trim())
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect();
        if lines.len() > 1 {
            return Ok(lines);
        }
    }

    items.into_iter().map(decode_python_string).collect()
}

fn parse_access_list(raw: &str) -> Result<Vec<Vec<usize>>> {
    let body = list_body(raw)?;
    split_top_level_items(body)?
        .into_iter()
        .enumerate()
        .map(|(step, item)| parse_access_entry(item, step))
        .collect()
}

fn parse_access_entry(raw: &str, step: usize) -> Result<Vec<usize>> {
    let raw = raw.trim();
    if is_all(raw) {
        return Ok((0..step).collect());
    }

    let mut deps = if raw.starts_with('[') && raw.ends_with(']') {
        let nested = split_top_level_items(list_body(raw)?)?;
        if nested.len() == 1 && is_all(nested[0]) {
            return Ok((0..step).collect());
        }
        if nested.iter().any(|item| is_all(item)) {
            return Err(FuguError::Conductor(format!(
                "step {step} mixes 'all' with explicit access indices"
            )));
        }
        nested
            .into_iter()
            .map(|item| {
                unquote(item).trim().parse::<usize>().map_err(|e| {
                    FuguError::Conductor(format!(
                        "bad access_list value at step {step}: {item:?}: {e}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?
    } else if raw.is_empty() {
        Vec::new()
    } else {
        vec![unquote(raw).trim().parse::<usize>().map_err(|e| {
            FuguError::Conductor(format!(
                "bad access_list value at step {step}: {raw:?}: {e}"
            ))
        })?]
    };

    deps.sort_unstable();
    deps.dedup();
    Ok(deps)
}

fn list_body(raw: &str) -> Result<&str> {
    let raw = raw.trim();
    raw.strip_prefix('[')
        .and_then(|body| body.strip_suffix(']'))
        .ok_or_else(|| FuguError::Conductor(format!("expected a bracketed list, got {raw:?}")))
}

/// Split a Python-ish list on top-level commas without splitting nested lists
/// or commas inside quoted subtask strings.
fn split_top_level_items(input: &str) -> Result<Vec<&str>> {
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut square = 0usize;
    let mut round = 0usize;
    let mut curly = 0usize;
    let mut quote = None;
    let mut escaped = false;

    for (index, ch) in input.char_indices() {
        if let Some(delimiter) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == delimiter {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '[' => square += 1,
            ']' => {
                square = square.checked_sub(1).ok_or_else(|| {
                    FuguError::Conductor("unbalanced ']' in workflow list".to_string())
                })?;
            }
            '(' => round += 1,
            ')' => {
                round = round.checked_sub(1).ok_or_else(|| {
                    FuguError::Conductor("unbalanced ')' in workflow list".to_string())
                })?;
            }
            '{' => curly += 1,
            '}' => {
                curly = curly.checked_sub(1).ok_or_else(|| {
                    FuguError::Conductor("unbalanced '}' in workflow list".to_string())
                })?;
            }
            ',' if square == 0 && round == 0 && curly == 0 => {
                let item = input[start..index].trim();
                if !item.is_empty() {
                    items.push(item);
                }
                start = index + ch.len_utf8();
            }
            _ => {}
        }
    }

    if quote.is_some() || square != 0 || round != 0 || curly != 0 {
        return Err(FuguError::Conductor(
            "unbalanced nested value in workflow list".to_string(),
        ));
    }
    let item = input[start..].trim();
    if !item.is_empty() {
        items.push(item);
    }
    Ok(items)
}

fn decode_python_string(raw: &str) -> Result<String> {
    let raw = raw.trim();
    if !is_quoted(raw) {
        return Ok(raw.to_string());
    }
    let body = &raw[1..raw.len() - 1];
    let mut output = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            output.push(ch);
            continue;
        }
        let escaped = chars.next().ok_or_else(|| {
            FuguError::Conductor(format!("unterminated escape in subtask {raw:?}"))
        })?;
        output.push(match escaped {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '\\' => '\\',
            '\'' => '\'',
            '"' => '"',
            other => other,
        });
    }
    Ok(output)
}

fn is_quoted(raw: &str) -> bool {
    let bytes = raw.trim().as_bytes();
    bytes.len() >= 2
        && matches!(
            (bytes.first(), bytes.last()),
            (Some(b'\''), Some(b'\'')) | (Some(b'"'), Some(b'"'))
        )
}

fn unquote(raw: &str) -> &str {
    let raw = raw.trim();
    if is_quoted(raw) {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn is_all(raw: &str) -> bool {
    unquote(raw).trim().eq_ignore_ascii_case("all")
}

fn normalize_smart_quotes(text: &str) -> String {
    text.chars()
        .map(|ch| match ch {
            '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
            '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => '"',
            other => other,
        })
        .collect()
}

/// Extract the first balanced `{...}` JSON object substring from `text`.
fn extract_json_object(text: &str) -> Option<String> {
    let start = text.find('{')?;
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

/// Fallback parser for a tag-based workflow representation.
fn parse_tagged_workflow(text: &str) -> Result<WorkflowDescriptor> {
    let model_ids_s = extract_tag(text, "model_ids")
        .ok_or_else(|| FuguError::Conductor("no workflow JSON or <model_ids> tag found".into()))?;
    let subtasks_s = extract_tag(text, "subtasks")
        .ok_or_else(|| FuguError::Conductor("missing <subtasks> tag".into()))?;
    let access_s = extract_tag(text, "access_list")
        .ok_or_else(|| FuguError::Conductor("missing <access_list> tag".into()))?;

    let model_ids: Vec<usize> = model_ids_s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| FuguError::Conductor(format!("bad model_ids: {e}")))?;

    let subtasks: Vec<String> = subtasks_s
        .lines()
        .map(|l| l.trim().trim_start_matches('-').trim())
        .filter(|l| !l.is_empty())
        .map(|l| l.to_string())
        .collect();

    // Tagged output historically used one access row per line. Newer model
    // completions sometimes place the complete nested list on one line, so
    // accept both representations (and the same `all` keyword as the DSL).
    let access_rows: Vec<&str> = access_s
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let access_list = match parse_access_list(&access_s) {
        Ok(entries) if entries.len() == model_ids.len() => entries,
        _ => parse_access_list(&format!("[{}]", access_rows.join(",")))?,
    };

    Ok(WorkflowDescriptor {
        model_ids,
        subtasks,
        access_list,
    })
}

/// Extract the inner text of a `<tag>...</tag>` block.
fn extract_tag(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)? + open.len();
    let end = text[start..].find(&close)? + start;
    Some(text[start..end].trim().to_string())
}

// ---------------------------------------------------------------------------
// DAG execution
// ---------------------------------------------------------------------------

/// Executes a [`WorkflowDescriptor`] against a worker pool in topological order.
pub struct DagExecutor {
    workers: Arc<WorkerPool>,
    /// Ordered worker IDs; `model_ids[i]` maps into this list modulo its
    /// length, matching upstream OpenFugu's replaceable-slot behavior.
    worker_ids: Vec<WorkerId>,
}

impl DagExecutor {
    /// Create an executor over the given pool and ordered worker IDs.
    pub fn new(workers: Arc<WorkerPool>, worker_ids: Vec<WorkerId>) -> Self {
        Self {
            workers,
            worker_ids,
        }
    }

    /// Number of worker slots available for `model_ids` indexing.
    pub fn num_workers(&self) -> usize {
        self.worker_ids.len()
    }

    /// Execute the workflow, returning the sink step's reply plus every
    /// intermediate step. The query stays in this public signature because
    /// planning and execution are commonly called together; upstream workers
    /// receive the authored subtask and explicitly visible predecessor context.
    pub async fn execute(&self, workflow: &WorkflowDescriptor, query: &str) -> Result<UltraResult> {
        validate_workflow(workflow)?;

        let n = workflow.model_ids.len();
        if self.worker_ids.is_empty() {
            return Err(FuguError::Conductor(
                "no workers available for DAG execution".into(),
            ));
        }

        // Authored slots are reduced modulo the pool, matching upstream's
        // replaceable-slot behavior. That must not happen silently: a planner
        // naming an agent the pool does not have is a planning defect, and
        // swallowing it makes bad plans indistinguishable from good ones.
        let pool_len = self.worker_ids.len();
        for (i, &m) in workflow.model_ids.iter().enumerate() {
            if m >= pool_len {
                warn!(
                    step = i,
                    authored_slot = m,
                    resolved_slot = m % pool_len,
                    pool = pool_len,
                    "workflow names a worker slot outside the pool; wrapping modulo pool size"
                );
            }
        }

        let order = topo_order(workflow)?;
        info!(steps = n, "Ultra DAG execution start");

        let mut replies: Vec<Option<String>> = vec![None; n];

        for idx in order {
            let deps = &workflow.access_list[idx];
            let visible: Vec<VisibleStep<'_>> = deps
                .iter()
                .filter_map(|&j| {
                    replies[j].as_deref().map(|reply| VisibleStep {
                        agent_id: workflow.model_ids[j] % pool_len,
                        subtask: &workflow.subtasks[j],
                        reply,
                    })
                })
                .collect();

            let messages = build_step_messages(query, &workflow.subtasks[idx], &visible);
            let resolved_slot = workflow.model_ids[idx] % pool_len;
            let worker_id = &self.worker_ids[resolved_slot];

            debug!(step = idx, worker = %worker_id, deps = ?deps, "Ultra step dispatch");

            let response = self
                .workers
                .dispatch(worker_id, AgentRole::Worker, &messages)
                .await
                .map_err(|e| {
                    FuguError::Conductor(format!("Ultra step {idx} on {worker_id} failed: {e}"))
                })?;

            replies[idx] = Some(response.content);
        }

        // Assemble ordered step records.
        let steps: Vec<WorkflowStep> = (0..n)
            .map(|idx| WorkflowStep {
                idx,
                agent_id: workflow.model_ids[idx] % self.worker_ids.len(),
                subtask: workflow.subtasks[idx].clone(),
                sees: workflow.access_list[idx].clone(),
                reply: replies[idx].clone().unwrap_or_default(),
            })
            .collect();

        // Final answer = the last authored step (the intended synthesis/sink).
        let final_text = replies[n - 1].clone().unwrap_or_default();

        info!(steps = n, "Ultra DAG execution complete");

        Ok(UltraResult {
            final_text,
            steps,
            workflow: workflow.clone(),
        })
    }
}

/// Compute a topological ordering of workflow steps.
///
/// Edge `j → i` for every `j ∈ access_list[i]`. Ties are broken by original
/// index for determinism. Returns an error if the dependency graph has a cycle.
pub fn topo_order(workflow: &WorkflowDescriptor) -> Result<Vec<usize>> {
    let n = workflow.model_ids.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, deps) in workflow.access_list.iter().enumerate() {
        // Deduplicate dependencies so in-degree stays accurate.
        let mut seen = std::collections::HashSet::new();
        for &j in deps {
            if seen.insert(j) {
                adj[j].push(i);
                indeg[i] += 1;
            }
        }
    }

    // Ready set processed in ascending index order for a stable result.
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    // Sort before the first pop too; otherwise an all-independent workflow
    // starts with its highest authored index.
    ready.sort_unstable_by(|a, b| b.cmp(a));
    let mut order = Vec::with_capacity(n);

    while let Some(node) = ready.pop() {
        order.push(node);
        for &next in &adj[node] {
            indeg[next] -= 1;
            if indeg[next] == 0 {
                ready.push(next);
            }
        }
        // Keep the largest index at the end so `pop` yields the smallest.
        ready.sort_unstable_by(|a, b| b.cmp(a));
    }

    if order.len() != n {
        return Err(FuguError::Conductor(
            "workflow access_list contains a cycle".into(),
        ));
    }
    Ok(order)
}

#[derive(Debug, Clone, Copy)]
struct VisibleStep<'a> {
    /// The slot that actually ran the step, i.e. the authored id already
    /// reduced modulo the pool size. Prompts and [`WorkflowStep::agent_id`]
    /// must agree, otherwise a wrapped plan reports two different agents for
    /// the same step.
    agent_id: usize,
    subtask: &'a str,
    reply: &'a str,
}

/// Build the single user message used by the Ultra executor.
///
/// The message has three parts, in order:
///
/// 1. the original user question — a subtask like "produce a first answer to
///    the query" is meaningless without it, and planners are not required to
///    restate the question inside every subtask;
/// 2. the subtask/response pair of every explicitly visible predecessor;
/// 3. this step's own authored subtask.
fn build_step_messages(query: &str, subtask: &str, visible: &[VisibleStep<'_>]) -> Vec<Message> {
    let mut user = format!("USER QUESTION:\n{}\n", query.trim());

    if !visible.is_empty() {
        user.push_str("\nContext from earlier agents:");
        for step in visible {
            user.push_str(&format!(
                "\n<Subtask assigned to Agent {agent}>{subtask}</Subtask assigned to Agent {agent}>\
                 \n<Agent {agent} response>{reply}</Agent {agent} response>",
                agent = step.agent_id,
                subtask = step.subtask,
                reply = step.reply.trim(),
            ));
        }
        user.push('\n');
    }

    user.push_str(&format!("\nYour subtask: {subtask}"));
    vec![Message::user(user)]
}

/// Build the prompt consumed by a real Conductor model.
pub fn conductor_messages(query: &str, worker_ids: &[WorkerId]) -> Vec<Message> {
    let pool = worker_ids
        .iter()
        .enumerate()
        .map(|(index, worker)| format!("  {index}: {worker}"))
        .collect::<Vec<_>>()
        .join("\n");
    let system = format!("{CONDUCTOR_SYSTEM_PROMPT}\n\nAVAILABLE LANGUAGE MODELS:\n{pool}");
    vec![
        Message::system(system),
        Message::user(format!("USER QUESTION: {query}")),
    ]
}

/// Ask a configured worker model to author an Ultra workflow, then parse it.
///
/// `conductor_id` is a worker-pool ID, so any model behind the common worker
/// abstraction can be used as the planner.
pub async fn plan_with_worker(
    workers: &WorkerPool,
    conductor_id: &WorkerId,
    query: &str,
    worker_ids: &[WorkerId],
) -> Result<WorkflowDescriptor> {
    let response = workers
        .dispatch(
            conductor_id,
            AgentRole::Worker,
            &conductor_messages(query, worker_ids),
        )
        .await
        .map_err(|error| {
            FuguError::Conductor(format!("Conductor model {conductor_id} failed: {error}"))
        })?;
    parse_workflow(&response.content)
}

// ---------------------------------------------------------------------------
// Local conductor (dependency-free planner)
// ---------------------------------------------------------------------------

/// Produces a [`WorkflowDescriptor`] from a query. In upstream Fugu-Ultra this
/// is a 7B LM; here it is any planner.
pub trait WorkflowPlanner {
    fn plan(&self, query: &str, num_workers: usize) -> Result<WorkflowDescriptor>;
}

/// A dependency-free heuristic planner: a canonical solve → critique →
/// synthesize pipeline that spreads steps across the available worker slots.
///
/// This lets the Conductor line run end-to-end locally without a real planner
/// model, and gives a sensible default DAG.
#[derive(Debug, Clone, Default)]
pub struct LocalConductor;

impl WorkflowPlanner for LocalConductor {
    fn plan(&self, _query: &str, num_workers: usize) -> Result<WorkflowDescriptor> {
        if num_workers == 0 {
            return Err(FuguError::Conductor("cannot plan with zero workers".into()));
        }
        let pick = |i: usize| i % num_workers;
        let wf = WorkflowDescriptor {
            model_ids: vec![pick(0), pick(1), pick(2)],
            subtasks: vec![
                "Produce a first, complete answer to the query.".to_string(),
                "Critique the previous answer: list concrete errors, gaps, and \
                 improvements. Do not rewrite it yet."
                    .to_string(),
                "Using the first answer and the critique, produce the final, \
                 corrected answer."
                    .to_string(),
            ],
            access_list: vec![vec![], vec![0], vec![0, 1]],
        };
        validate_workflow(&wf)?;
        Ok(wf)
    }
}

/// End-to-end Fugu-Ultra orchestrator: plan a workflow, then execute it.
pub struct UltraOrchestrator<P: WorkflowPlanner> {
    planner: P,
    executor: DagExecutor,
}

impl<P: WorkflowPlanner> UltraOrchestrator<P> {
    /// Build an orchestrator from a planner and an executor.
    pub fn new(planner: P, executor: DagExecutor) -> Self {
        Self { planner, executor }
    }

    /// Plan a workflow for `query` and execute it end-to-end.
    pub async fn run(&self, query: &str) -> Result<UltraResult> {
        let workflow = self.planner.plan(query, self.executor.num_workers())?;
        if workflow.model_ids.is_empty() {
            warn!("planner returned an empty workflow");
        }
        self.executor.execute(&workflow, query).await
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_workflow_json() {
        let text = r#"Here is the plan:
        {"model_ids": [0, 1, 2], "subtasks": ["a", "b", "c"], "access_list": [[], [0], [0, 1]]}
        done."#;
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1, 2]);
        assert_eq!(wf.subtasks, vec!["a", "b", "c"]);
        assert_eq!(wf.access_list, vec![vec![], vec![0], vec![0, 1]]);
    }

    #[test]
    fn test_parse_workflow_python_list_dsl() {
        let text = r#"
            I will use this workflow:
            model_id: [0, 1, 2]
            subtasks: ['Solve the problem, carefully', "Audit the result", 'Synthesize']
            access_list: [[], [0], 'all']
        "#;
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1, 2]);
        assert_eq!(
            wf.subtasks,
            vec![
                "Solve the problem, carefully",
                "Audit the result",
                "Synthesize"
            ]
        );
        assert_eq!(wf.access_list, vec![vec![], vec![0], vec![0, 1]]);
    }

    #[test]
    fn test_parse_workflow_python_aliases_and_smart_quotes() {
        let text = "\
            model ids = [0, 1]\n\
            subtask = [“Draft, with evidence”, ‘Polish the answer’]\n\
            access = [[], “all”]";
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1]);
        assert_eq!(
            wf.subtasks,
            vec!["Draft, with evidence", "Polish the answer"]
        );
        assert_eq!(wf.access_list, vec![vec![], vec![0]]);
    }

    #[test]
    fn test_parse_workflow_python_csv_fallback() {
        let text = "\
            model_ids: [0, 1, 2]\n\
            subtasks: [draft an answer, critique it, synthesize the final]\n\
            access_list: [[], [0], [0, 1]]";
        let wf = parse_workflow(text).unwrap();
        assert_eq!(
            wf.subtasks,
            vec!["draft an answer", "critique it", "synthesize the final"]
        );
    }

    #[test]
    fn test_parse_workflow_json_alias_and_all() {
        let text = r#"{
            "model_id": [0, 1, 2],
            "subtask": ["a", "b", "c"],
            "access": [[], [0], "all"]
        }"#;
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1, 2]);
        assert_eq!(wf.access_list, vec![vec![], vec![0], vec![0, 1]]);
    }

    #[test]
    fn test_parse_workflow_truncates_to_five_steps() {
        let text = "\
            model_ids: [0, 1, 2, 3, 4, 5]\n\
            subtasks: [a, b, c, d, e, f]\n\
            access_list: [[], [0], [1], [2], [3], [4]]";
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1, 2, 3, 4]);
        assert_eq!(wf.subtasks, vec!["a", "b", "c", "d", "e"]);
        assert_eq!(wf.access_list.len(), MAX_WORKFLOW_STEPS);
    }

    #[test]
    fn test_parse_workflow_rejects_non_earlier_dependencies() {
        let forward = "\
            model_id: [0, 1]\n\
            subtasks: [a, b]\n\
            access_list: [[1], []]";
        let self_reference = "\
            model_id: [0, 1]\n\
            subtasks: [a, b]\n\
            access_list: [[], [1]]";
        assert!(parse_workflow(forward).is_err());
        assert!(parse_workflow(self_reference).is_err());
    }

    #[test]
    fn test_parse_workflow_length_mismatch() {
        let text = r#"{"model_ids": [0, 1], "subtasks": ["a"], "access_list": [[], [0]]}"#;
        assert!(parse_workflow(text).is_err());
    }

    #[test]
    fn test_parse_workflow_out_of_range_dep() {
        let text = r#"{"model_ids": [0], "subtasks": ["a"], "access_list": [[3]]}"#;
        assert!(parse_workflow(text).is_err());
    }

    #[test]
    fn test_parse_workflow_tagged_fallback() {
        let text = "\
            <model_ids>0, 1</model_ids>\n\
            <subtasks>\n- first\n- second\n</subtasks>\n\
            <access_list>\n[]\n[0]\n</access_list>";
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.model_ids, vec![0, 1]);
        assert_eq!(wf.subtasks, vec!["first", "second"]);
        assert_eq!(wf.access_list, vec![vec![], vec![0]]);
    }

    #[test]
    fn test_parse_workflow_tagged_all() {
        let text = "\
            <model_ids>0, 1, 2</model_ids>\n\
            <subtasks>\n- first\n- second\n- third\n</subtasks>\n\
            <access_list>\n[]\n[0]\nall\n</access_list>";
        let wf = parse_workflow(text).unwrap();
        assert_eq!(wf.access_list, vec![vec![], vec![0], vec![0, 1]]);
    }

    #[test]
    fn test_topo_order_linear() {
        let wf = WorkflowDescriptor {
            model_ids: vec![0, 0, 0],
            subtasks: vec!["a".into(), "b".into(), "c".into()],
            access_list: vec![vec![], vec![0], vec![0, 1]],
        };
        let order = topo_order(&wf).unwrap();
        assert_eq!(order, vec![0, 1, 2]);
    }

    #[test]
    fn test_topo_order_diamond() {
        // 0 → {1,2} → 3
        let wf = WorkflowDescriptor {
            model_ids: vec![0, 0, 0, 0],
            subtasks: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            access_list: vec![vec![], vec![0], vec![0], vec![1, 2]],
        };
        let order = topo_order(&wf).unwrap();
        assert_eq!(order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_topo_order_preserves_independent_authored_steps() {
        let wf = WorkflowDescriptor {
            model_ids: vec![0, 0, 0],
            subtasks: vec!["a".into(), "b".into(), "c".into()],
            access_list: vec![vec![], vec![], vec![]],
        };
        assert_eq!(topo_order(&wf).unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn test_topo_order_cycle_errors() {
        let wf = WorkflowDescriptor {
            model_ids: vec![0, 0],
            subtasks: vec!["a".into(), "b".into()],
            access_list: vec![vec![1], vec![0]], // 0↔1 cycle
        };
        assert!(topo_order(&wf).is_err());
    }

    #[test]
    fn test_local_conductor_plan_valid() {
        let planner = LocalConductor;
        let wf = planner.plan("solve this", 3).unwrap();
        assert_eq!(wf.model_ids.len(), 3);
        assert_eq!(wf.subtasks.len(), 3);
        assert_eq!(wf.access_list.len(), 3);
        // Model ids must be within the worker slot range.
        assert!(wf.model_ids.iter().all(|&m| m < 3));
        // Must be acyclic.
        assert!(topo_order(&wf).is_ok());
    }

    #[test]
    fn test_local_conductor_wraps_worker_slots() {
        // With a single worker, all steps must map to slot 0.
        let wf = LocalConductor.plan("q", 1).unwrap();
        assert!(wf.model_ids.iter().all(|&m| m == 0));
    }

    #[test]
    fn test_local_conductor_zero_workers_errors() {
        assert!(LocalConductor.plan("q", 0).is_err());
    }

    #[test]
    fn test_build_step_messages_includes_context() {
        let visible = [VisibleStep {
            agent_id: 3,
            subtask: "Solve it.",
            reply: " prior answer ",
        }];
        let msgs = build_step_messages("What is 2+2?", "Critique it.", &visible);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, crate::types::Role::User);
        assert!(msgs[0]
            .content
            .contains("<Subtask assigned to Agent 3>Solve it.</Subtask assigned to Agent 3>"));
        assert!(msgs[0]
            .content
            .contains("<Agent 3 response>prior answer</Agent 3 response>"));
        assert!(msgs[0].content.contains("Your subtask: Critique it."));
        assert!(
            msgs[0].content.contains("What is 2+2?"),
            "the user question must reach every step"
        );
    }

    /// Regression guard. A subtask such as "answer the query" is unusable on its
    /// own, so even a source step with no predecessors must still be told what
    /// the user actually asked.
    #[test]
    fn test_build_step_messages_without_context_still_carries_the_query() {
        let msgs = build_step_messages("What is 2+2?", "Solve it.", &[]);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, crate::types::Role::User);
        assert!(
            msgs[0].content.contains("What is 2+2?"),
            "a source step must still receive the user question, got: {}",
            msgs[0].content
        );
        assert!(msgs[0].content.contains("Your subtask: Solve it."));
        // No predecessors, so no agent context block.
        assert!(!msgs[0].content.contains("<Agent "));
    }

    #[test]
    fn test_conductor_messages_include_pool_and_query() {
        let workers = vec![WorkerId("alpha".into()), WorkerId("beta".into())];
        let messages = conductor_messages("solve this", &workers);
        assert_eq!(messages.len(), 2);
        assert!(messages[0].content.contains("0: alpha"));
        assert!(messages[0].content.contains("1: beta"));
        assert!(messages[1].content.contains("solve this"));
    }

    #[test]
    fn test_extract_json_object_balanced() {
        let text = r#"prefix {"a": {"b": 1}} suffix"#;
        let obj = extract_json_object(text).unwrap();
        assert_eq!(obj, r#"{"a": {"b": 1}}"#);
    }
}
