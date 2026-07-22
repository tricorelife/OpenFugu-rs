use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Chat message role
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Role::System => write!(f, "system"),
            Role::User => write!(f, "user"),
            Role::Assistant => write!(f, "assistant"),
            Role::Tool => write!(f, "tool"),
        }
    }
}

/// A single chat message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }
}

/// Tool call from assistant
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

/// Function call details
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

/// OpenAI-compatible chat completion request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Non-standard extension: coordinator mode. `Some("perstep")` selects the
    /// per-step TRINITY coordinator; anything else uses the classic multi-round
    /// `orchestrate` loop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator: Option<String>,
    /// Non-standard extension: k-of-n agent availability mask for routing.
    /// Length must equal the router's worker count when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_mask: Option<AgentMask>,
}

fn default_temperature() -> f32 {
    0.7
}

fn default_max_tokens() -> Option<u32> {
    Some(2048)
}

/// Generation controls forwarded to OpenAI-compatible workers.
#[derive(Debug, Clone, Default)]
pub struct GenerationOptions {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: Option<Vec<String>>,
    pub tools: Option<Vec<ToolDefinition>>,
}

impl From<&ChatCompletionRequest> for GenerationOptions {
    fn from(request: &ChatCompletionRequest) -> Self {
        Self {
            max_tokens: request.max_tokens,
            temperature: Some(request.temperature),
            top_p: request.top_p,
            stop: request.stop.clone(),
            tools: request.tools.clone(),
        }
    }
}

/// Tool definition for function calling
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

/// Function definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// OpenAI-compatible chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

/// A single choice in the response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: String,
}

/// Token usage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Streaming chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

/// A single choice in a streaming chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

/// Delta content in streaming
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Worker model identifier
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct WorkerId(pub String);

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Agent role in the TRINITY system
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum AgentRole {
    /// Standard worker — executes the task
    Worker,
    /// Thinker — provides reasoning/analysis
    Thinker,
    /// Verifier — validates outputs
    Verifier,
}

impl std::fmt::Display for AgentRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentRole::Worker => write!(f, "worker"),
            AgentRole::Thinker => write!(f, "thinker"),
            AgentRole::Verifier => write!(f, "verifier"),
        }
    }
}

/// Routing decision from the TRINITY router
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    /// Selected worker ID
    pub worker_id: WorkerId,
    /// Assigned role
    pub role: AgentRole,
    /// Confidence scores for all workers
    pub worker_scores: HashMap<WorkerId, f32>,
    /// Confidence scores for all roles
    pub role_scores: HashMap<AgentRole, f32>,
    /// Override role suggested by thinker (from <suggested_role> tag)
    pub suggested_role_override: Option<AgentRole>,
    /// Suggestion text from thinker (from <suggestion> tag, passed to next worker)
    pub suggestion: Option<String>,
}

/// Worker response
#[derive(Debug, Clone)]
pub struct WorkerResponse {
    pub content: String,
    pub worker_id: WorkerId,
    pub role: AgentRole,
    pub usage: Option<Usage>,
    pub finish_reason: String,
}

/// Boolean mask for available agents. `true` = agent available for routing.
/// When all `false` or `None`, all agents are available.
pub type AgentMask = Vec<bool>;

/// Conversation turn in the coordination loop
#[derive(Debug, Clone)]
pub struct CoordinationTurn {
    pub turn_id: usize,
    pub routing: RoutingDecision,
    pub response: WorkerResponse,
}

/// Final orchestration result
#[derive(Debug, Clone)]
pub struct OrchestrationResult {
    pub turns: Vec<CoordinationTurn>,
    pub final_response: String,
    pub accepted: bool,
    pub total_tokens: u32,
    /// Accumulated solver <think>...</think> blocks as <reference_thought_N> tags
    pub reference_thoughts: Vec<String>,
}

// ---------------------------------------------------------------------------
// Per-step TRINITY coordinator types
// ---------------------------------------------------------------------------

/// A single turn in the per-step coordination loop
#[derive(Debug, Clone)]
pub struct Turn {
    pub turn: usize,
    pub agent_id: usize,
    pub role_name: String,
    pub reply: String,
    pub usage: Option<Usage>,
}

/// How the coordination loop terminated
#[derive(Debug, Clone, PartialEq)]
pub enum TerminationReason {
    VerifierAccept,
    VerifierReject,
    MaxTurns,
    VerifierNoResponse,
}

impl std::fmt::Display for TerminationReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VerifierAccept => write!(f, "verifier_accept"),
            Self::VerifierReject => write!(f, "verifier_reject"),
            Self::MaxTurns => write!(f, "max_turns"),
            Self::VerifierNoResponse => write!(f, "verifier_no_response"),
        }
    }
}

/// Result from a per-step coordinator run
#[derive(Debug, Clone)]
pub struct RunResult {
    pub final_text: String,
    pub turns: Vec<Turn>,
    pub terminated_by: TerminationReason,
}

// ---------------------------------------------------------------------------
// Fugu-Ultra DAG executor types
// ---------------------------------------------------------------------------

/// Describes a parsed 3-list workflow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowDescriptor {
    pub model_ids: Vec<usize>,
    pub subtasks: Vec<String>,
    pub access_list: Vec<Vec<usize>>,
}

/// A single step in an Ultra workflow DAG
#[derive(Debug, Clone)]
pub struct WorkflowStep {
    pub idx: usize,
    pub agent_id: usize,
    pub subtask: String,
    pub sees: Vec<usize>,
    pub reply: String,
}

/// Result from an Ultra workflow execution
#[derive(Debug, Clone)]
pub struct UltraResult {
    pub final_text: String,
    pub steps: Vec<WorkflowStep>,
    pub workflow: WorkflowDescriptor,
}
