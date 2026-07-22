use crate::types::Message;

/// Format messages into OpenFugu's exact raw `role: content` transcript.
///
/// This is CRITICAL for router accuracy. The original OpenFugu project found that:
/// - Chat template format: ~5% joint accuracy
/// - Raw "role: content" format: ~95% joint accuracy
///
/// # Example
///
/// ```
/// use fugufork::types::Message;
/// use fugufork::format::format_messages_raw;
///
/// let messages = vec![
///     Message::system("You are a helpful assistant."),
///     Message::user("Hello!"),
/// ];
/// let formatted = format_messages_raw(&messages);
/// assert_eq!(formatted, "system: You are a helpful assistant.\nuser: Hello!");
/// ```
pub fn format_messages_raw(messages: &[Message]) -> String {
    // Deliberately no trailing newline: upstream uses `"\n".join(...)`, and
    // the extra token changes the penultimate hidden state and route logits.
    messages
        .iter()
        .map(|message| format!("{}: {}", message.role, message.content))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Format messages with a trailing assistant prompt for routing.
///
/// This adds "assistant: " at the end to prime the model for generating
/// the routing decision.
pub fn format_messages_raw_with_prompt(messages: &[Message]) -> String {
    let mut output = format_messages_raw(messages);
    if !output.is_empty() {
        output.push('\n');
    }
    output.push_str("assistant: ");
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    #[test]
    fn test_format_single_message() {
        let messages = vec![Message::user("Hello")];
        let result = format_messages_raw(&messages);
        assert_eq!(result, "user: Hello");
    }

    #[test]
    fn test_format_multiple_messages() {
        let messages = vec![
            Message::system("You are helpful."),
            Message::user("Hi"),
            Message::assistant("Hello!"),
        ];
        let result = format_messages_raw(&messages);
        assert_eq!(
            result,
            "system: You are helpful.\nuser: Hi\nassistant: Hello!"
        );
    }

    #[test]
    fn test_format_with_prompt() {
        let messages = vec![Message::user("Question?")];
        let result = format_messages_raw_with_prompt(&messages);
        assert_eq!(result, "user: Question?\nassistant: ");
    }

    #[test]
    fn test_format_empty() {
        let messages: Vec<Message> = vec![];
        let result = format_messages_raw(&messages);
        assert_eq!(result, "");
    }

    #[test]
    fn test_format_multiline_content() {
        let messages = vec![Message::new(Role::User, "Line 1\nLine 2\nLine 3")];
        let result = format_messages_raw(&messages);
        assert_eq!(result, "user: Line 1\nLine 2\nLine 3");
    }
}
