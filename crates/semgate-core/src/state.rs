//! Conversation state for Responses API requests that continue an earlier
//! response with `previous_response_id`.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, MutexGuard};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{ContextFingerprint, ConversationState, ConversationStateResolver, QueryKey, jcs};

const STATE_DOMAIN: &[u8] = b"semgate/state/v1\0";

/// Digest of a completed conversation turn: the context it ran in, the
/// question, and the model's output items.
///
/// `id` fields are removed from the output first, so two responses with the
/// same content lead to the same state even though the provider gave them
/// different IDs. Follow-up questions to either can then share cache entries.
pub fn conversation_state(
    context: &ContextFingerprint,
    query: &QueryKey,
    output: &Value,
) -> ConversationState {
    let mut output = output.clone();
    strip_ids(&mut output);
    let canonical = jcs::to_vec(&output);
    let mut hasher = Sha256::new();
    hasher.update(STATE_DOMAIN);
    hasher.update(context.0);
    hasher.update(query.0);
    hasher.update((canonical.len() as u64).to_be_bytes());
    hasher.update(&canonical);
    ConversationState(hasher.finalize().into())
}

fn strip_ids(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("id");
            map.values_mut().for_each(strip_ids);
        }
        Value::Array(items) => items.iter_mut().for_each(strip_ids),
        _ => {}
    }
}

#[derive(Default)]
struct Inner {
    states: HashMap<String, (ConversationState, u64)>,
    order: BTreeMap<u64, String>,
    tick: u64,
}

/// A bounded map from response IDs to conversation states, used to resolve
/// `previous_response_id`. The oldest record is dropped when full.
pub struct ConversationStates {
    capacity: usize,
    inner: Mutex<Inner>,
}

impl ConversationStates {
    /// Create an empty map holding at most `capacity` response IDs.
    pub fn new(capacity: usize) -> Self {
        ConversationStates {
            capacity,
            inner: Mutex::new(Inner::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Remember the state that `response_id` leaves the conversation in.
    pub fn record(&self, response_id: &str, state: ConversationState) {
        if self.capacity == 0 {
            return;
        }
        let mut inner = self.lock();
        inner.tick += 1;
        let tick = inner.tick;
        if let Some((_, old_tick)) = inner.states.insert(response_id.to_owned(), (state, tick)) {
            inner.order.remove(&old_tick);
        }
        inner.order.insert(tick, response_id.to_owned());
        while inner.states.len() > self.capacity {
            let Some((_, oldest)) = inner.order.pop_first() else {
                break;
            };
            inner.states.remove(&oldest);
        }
    }

    /// Number of response IDs currently remembered.
    pub fn len(&self) -> usize {
        self.lock().states.len()
    }

    /// Whether no response IDs are remembered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ConversationStateResolver for ConversationStates {
    fn resolve(&self, response_id: &str) -> Option<ConversationState> {
        self.lock().states.get(response_id).map(|(state, _)| *state)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn ids_do_not_affect_the_state() {
        let a = json!([{"id": "msg_1", "type": "message", "content": [{"type": "output_text", "text": "Hi"}]}]);
        let b = json!([{"id": "msg_2", "type": "message", "content": [{"type": "output_text", "text": "Hi"}]}]);
        let c = json!([{"id": "msg_3", "type": "message", "content": [{"type": "output_text", "text": "Bye"}]}]);
        let (ctx, q) = (ContextFingerprint([1; 32]), QueryKey([2; 32]));
        assert_eq!(
            conversation_state(&ctx, &q, &a),
            conversation_state(&ctx, &q, &b)
        );
        assert_ne!(
            conversation_state(&ctx, &q, &a),
            conversation_state(&ctx, &q, &c)
        );
        assert_ne!(
            conversation_state(&ctx, &q, &a),
            conversation_state(&ctx, &QueryKey([3; 32]), &a)
        );
    }

    #[test]
    fn bounded_and_resolvable() {
        let states = ConversationStates::new(2);
        states.record("resp_1", ConversationState([1; 32]));
        states.record("resp_2", ConversationState([2; 32]));
        states.record("resp_3", ConversationState([3; 32]));
        assert_eq!(states.len(), 2);
        assert_eq!(states.resolve("resp_1"), None);
        assert_eq!(states.resolve("resp_3"), Some(ConversationState([3; 32])));
    }
}
