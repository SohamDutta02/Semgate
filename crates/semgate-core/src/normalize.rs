//! Unicode NFC normalization of every string in a JSON value.
//!
//! "é" can be one code point (U+00E9) or two (U+0065 U+0301). Both render the
//! same, so both forms must produce the same fingerprint. Strings that are
//! already NFC (almost all of them) are left untouched without allocating.

use serde_json::{Map, Value};
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::NotCacheableReason;

/// Return `s` in NFC, without reallocating when it already is.
pub(crate) fn nfc_string(s: String) -> String {
    if is_nfc_quick(s.chars()) == IsNormalized::Yes {
        s
    } else {
        s.nfc().collect()
    }
}

/// Normalize every string and object key in `value` to NFC, in place.
///
/// Fails with [`NotCacheableReason::DuplicateKey`] if two keys of one object
/// become equal after normalization.
pub(crate) fn nfc_in_place(value: &mut Value) -> Result<(), NotCacheableReason> {
    match value {
        Value::String(s) => {
            if is_nfc_quick(s.chars()) != IsNormalized::Yes {
                *s = s.nfc().collect();
            }
        }
        Value::Array(items) => {
            for item in items {
                nfc_in_place(item)?;
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                nfc_in_place(item)?;
            }
            if map
                .keys()
                .any(|k| is_nfc_quick(k.chars()) != IsNormalized::Yes)
            {
                let old = std::mem::take(map);
                let mut rebuilt = Map::new();
                for (key, item) in old {
                    let key = nfc_string(key);
                    if rebuilt.insert(key, item).is_some() {
                        return Err(NotCacheableReason::DuplicateKey);
                    }
                }
                *map = rebuilt;
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    Ok(())
}
