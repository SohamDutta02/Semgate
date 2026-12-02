//! Strict JSON parsing: like `serde_json::from_slice`, but rejects objects
//! with duplicate keys.
//!
//! `serde_json` keeps the last value of a repeated key. Other parsers keep the
//! first. If Semgate and the backend disagree on which value a request
//! carries, a response could be cached under a context it was not generated
//! for, so such bodies are refused outright.

use std::fmt;

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::NotCacheableReason;

const DUPLICATE_KEY: &str = "semgate: duplicate object key";

/// Parse `bytes` as one JSON value, rejecting duplicate object keys.
pub(crate) fn parse(bytes: &[u8]) -> Result<Value, NotCacheableReason> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let StrictValue(value) = StrictValue::deserialize(&mut de).map_err(classify)?;
    de.end().map_err(classify)?;
    Ok(value)
}

fn classify(err: serde_json::Error) -> NotCacheableReason {
    if err.to_string().starts_with(DUPLICATE_KEY) {
        NotCacheableReason::DuplicateKey
    } else {
        NotCacheableReason::InvalidJson
    }
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor).map(StrictValue)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(StrictValue(v)) = seq.next_element()? {
            out.push(v);
        }
        Ok(Value::Array(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(de::Error::custom(DUPLICATE_KEY));
            }
            let StrictValue(v) = map.next_value()?;
            out.insert(key, v);
        }
        Ok(Value::Object(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_plain_json() {
        let v = parse(br#"{"a":[1,2.5,"x",null,true],"b":{"c":-3}}"#).expect("valid");
        assert_eq!(v["b"]["c"], -3);
    }

    #[test]
    fn rejects_duplicate_keys_at_any_depth() {
        assert_eq!(
            parse(br#"{"a":1,"a":2}"#),
            Err(NotCacheableReason::DuplicateKey)
        );
        assert_eq!(
            parse(br#"{"x":[{"model":"a","model":"b"}]}"#),
            Err(NotCacheableReason::DuplicateKey)
        );
    }

    #[test]
    fn rejects_invalid_and_trailing_input() {
        assert_eq!(parse(b"{"), Err(NotCacheableReason::InvalidJson));
        assert_eq!(parse(b"{} {}"), Err(NotCacheableReason::InvalidJson));
        assert_eq!(parse(b"1e400"), Err(NotCacheableReason::InvalidJson));
    }
}
