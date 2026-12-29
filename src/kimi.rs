//! Kimi K3 over Moonshot's OpenAI-compatible Chat Completions API.
//!
//! The conversion itself lives in `chat.rs`, shared with Qwen; production requests go through `chat::Dialect::of`.
//! This module keeps the Kimi-facing names for its tests. It is only compiled for tests (`#[cfg(test)] mod kimi` in main.rs).
use serde_json::{Value, json};

pub use crate::chat::{FIXED_SAMPLING, chat_messages, omit_fixed_sampling};

pub fn wire(body: &Value) -> Value {
    crate::chat::wire(crate::chat::KIMI, body)
}

pub fn response_from_chat(raw: &Value) -> Option<Value> {
    crate::chat::response_from_chat(crate::chat::KIMI, raw)
}

pub struct Stream(crate::chat::Stream);

impl Stream {
    pub fn new() -> Self {
        Self(crate::chat::Stream::new(crate::chat::KIMI))
    }

    pub fn feed(&mut self, raw: &Value) -> Vec<Value> {
        self.0.feed(raw)
    }

    pub fn finish(&mut self) -> Vec<Value> {
        self.0.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_has_chat_shape_data_uri_effort_and_no_fixed_sampling() {
        let body = json!({
            "model":"kimi-k3.2-flash", "stream":true, "reasoning":{"effort":"high"}, "instructions":"system prompt",
            "tool_choice":"required", "tools":[{"type":"function", "name":"click", "description":"press", "strict":true, "parameters":{"type":"object"}}],
            "input":[{"role":"user", "content":[{"type":"input_text", "text":"look"}, {"type":"input_image", "image_url":"data:image/jpeg;base64,QUJD"}]}]
        });
        let req = wire(&body);
        assert_eq!(req["reasoning_effort"], json!("high"));
        assert_eq!(req["messages"][0], json!({"role":"system", "content":"system prompt"}));
        assert_eq!(req["messages"][1]["content"][1]["image_url"]["url"], json!("data:image/jpeg;base64,QUJD"));
        assert_eq!(req["tools"][0]["function"]["name"], json!("click"));
        assert!(req.get("reasoning").is_none() && req.get("input").is_none() && req.get("instructions").is_none());
        for k in FIXED_SAMPLING {
            assert!(req.get(k).is_none(), "{k}");
        }
        let mut dirty = req;
        for (k, v) in [("temperature", 1.0), ("top_p", 1.0), ("presence_penalty", 0.0), ("frequency_penalty", 0.0)] {
            dirty[k] = json!(v);
        }
        omit_fixed_sampling(&mut dirty);
        for k in FIXED_SAMPLING {
            assert!(dirty.get(k).is_none(), "{k}");
        }
    }

    #[test]
    fn complete_tool_context_is_kept_as_assistant_tool_calls_and_tool_results() {
        let items = vec![
            json!({"role":"user", "content":[{"type":"input_text", "text":"open it"}]}),
            json!({"type":"reasoning", "content":[{"type":"reasoning_text", "text":"choose the button"}]}),
            json!({"type":"function_call", "id":"fc_0", "call_id":"call_42", "name":"click", "arguments":"{\"x\":1,\"y\":2}"}),
            json!({"type":"function_call_output", "call_id":"call_42", "output":"done"}),
            json!({"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"finished"}]}),
        ];
        let msgs = chat_messages(&items);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[1]["role"], json!("assistant"));
        assert_eq!(msgs[1]["reasoning_content"], json!("choose the button"));
        assert_eq!(msgs[1]["tool_calls"][0]["id"], json!("call_42"));
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!("{\"x\":1,\"y\":2}"));
        assert_eq!(msgs[2], json!({"role":"tool", "tool_call_id":"call_42", "content":"done"}));
        assert_eq!(msgs[3], json!({"role":"assistant", "content":"finished"}));
    }

    #[test]
    fn streamed_tool_arguments_reasoning_and_usage_become_one_completed_response() {
        let mut s = Stream::new();
        let mut events = vec![];
        events.extend(s.feed(&json!({"id":"chatcmpl-1", "choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think "}}]})));
        events.extend(s.feed(&json!({"id":"chatcmpl-1", "choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"act","arguments":"{\"steps\":["}}]}}]})));
        events.extend(s.feed(&json!({"id":"chatcmpl-1", "choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"do\":\"done\"}]}"}}]},"finish_reason":"tool_calls"}]})));
        events.extend(s.feed(&json!({"id":"chatcmpl-1", "choices":[], "usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":40},"completion_tokens_details":{"reasoning_tokens":7}}})));
        events.extend(s.finish());
        assert!(events.iter().any(|e| e["type"] == "response.reasoning_text.delta"));
        assert!(events.iter().any(|e| e["type"] == "response.output_item.added" && e["item"]["call_id"] == "call_1"));
        assert!(events.iter().any(|e| e["type"] == "response.function_call_arguments.delta"));
        let done = events.iter().find(|e| e["type"] == "response.function_call_arguments.done").unwrap();
        assert_eq!(done["arguments"], json!("{\"steps\":[{\"do\":\"done\"}]}"));
        let completed = events.last().unwrap();
        assert_eq!(completed["type"], json!("response.completed"));
        let r = &completed["response"];
        assert_eq!(r["id"], json!("chatcmpl-1"));
        assert_eq!(r["usage"]["input_tokens"], json!(100));
        assert_eq!(r["usage"]["input_tokens_details"]["cached_tokens"], json!(40));
        assert_eq!(r["usage"]["output_tokens"], json!(20));
        assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], json!(7));
        assert_eq!(r["output"][0]["type"], json!("reasoning"));
        assert_eq!(r["output"][1]["type"], json!("function_call"));
    }

    #[test]
    fn non_streaming_message_is_normalized_for_helper_requests() {
        let raw = json!({"id":"c2", "choices":[{"message":{"role":"assistant", "content":"是", "reasoning_content":"brief"}}], "usage":{"prompt_tokens":5,"completion_tokens":1}});
        let r = response_from_chat(&raw).unwrap();
        assert_eq!(r["output"].as_array().unwrap().iter().filter(|o| o["type"] == "message").count(), 1);
        assert_eq!(r["output"][1]["content"][0]["text"], json!("是"));
        assert_eq!(r["usage"]["input_tokens"], json!(5));
    }
}