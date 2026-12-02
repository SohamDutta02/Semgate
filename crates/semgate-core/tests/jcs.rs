//! RFC 8785 conformance: the RFC's own vectors, plus a cross-check against an
//! independent implementation on random JSON.

use proptest::prelude::*;
use semgate_core::jcs;
use serde_json::Value;

fn parse(s: &str) -> Value {
    serde_json::from_str(s).expect("test input is valid JSON")
}

/// RFC 8785 §3.2.2 input and its canonical form from §3.2.3.
#[test]
fn rfc8785_primitive_serialization() {
    // Written with `~` for each backslash so the escapes survive copy and
    // paste through tools that decode them; restored below.
    let input = r#"{
  "numbers": [333333333.33333329, 1E30, 4.50,
              2e-3, 0.000000000000000000000000001],
  "string": "~u20ac$~u000F~u000aA'~u0042~u0022~u005c~~~"~/",
  "literals": [null, true, false]
}"#
    .replace('~', "\\");
    let expected = r#"{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],"string":"€$\u000f\nA'B\"\\\\\"/"}"#;
    assert_eq!(jcs::to_string(&parse(&input)), expected);
}

/// RFC 8785 §3.2.3: members sort by UTF-16 code units, so the emoji (D83D
/// DE00) sorts before U+FB33 even though its code point is larger.
#[test]
fn rfc8785_property_sorting() {
    let input = r#"{
  "€": "Euro Sign",
  "\r": "Carriage Return",
  "דּ": "Hebrew Letter Dalet With Dagesh",
  "1": "One",
  "😀": "Emoji: Grinning Face",
  "\u0080": "Control",
  "ö": "Latin Small Letter O With Diaeresis"
}"#;
    let out = jcs::to_string(&parse(input));
    let expected_order = [
        "Carriage Return",
        "One",
        "Control",
        "Latin Small Letter O With Diaeresis",
        "Euro Sign",
        "Emoji: Grinning Face",
        "Hebrew Letter Dalet With Dagesh",
    ];
    let positions: Vec<usize> = expected_order
        .iter()
        .map(|value| out.find(value).expect("value present"))
        .collect();
    assert!(
        positions.windows(2).all(|w| w[0] < w[1]),
        "wrong order: {out}"
    );
}

/// RFC 8785 Appendix B: IEEE 754 bit patterns and their expected forms.
/// (NaN and Infinity cannot occur: JSON cannot express them and the strict
/// parser rejects out-of-range numbers.)
#[test]
fn rfc8785_number_serialization() {
    const CASES: &[(u64, &str)] = &[
        (0x0000000000000000, "0"),
        (0x8000000000000000, "0"),
        (0x0000000000000001, "5e-324"),
        (0x8000000000000001, "-5e-324"),
        (0x7fefffffffffffff, "1.7976931348623157e+308"),
        (0xffefffffffffffff, "-1.7976931348623157e+308"),
        (0x4340000000000000, "9007199254740992"),
        (0xc340000000000000, "-9007199254740992"),
        (0x4430000000000000, "295147905179352830000"),
        (0x44b52d02c7e14af5, "9.999999999999997e+22"),
        (0x44b52d02c7e14af6, "1e+23"),
        (0x44b52d02c7e14af7, "1.0000000000000001e+23"),
        (0x444b1ae4d6e2ef4e, "999999999999999700000"),
        (0x444b1ae4d6e2ef4f, "999999999999999900000"),
        (0x444b1ae4d6e2ef50, "1e+21"),
        (0x3eb0c6f7a0b5ed8c, "9.999999999999997e-7"),
        (0x3eb0c6f7a0b5ed8d, "0.000001"),
        (0x41b3de4355555553, "333333333.3333332"),
        (0x41b3de4355555554, "333333333.33333325"),
        (0x41b3de4355555555, "333333333.3333333"),
        (0x41b3de4355555556, "333333333.3333334"),
        (0x41b3de4355555557, "333333333.33333343"),
        (0xbecbf647612f3696, "-0.0000033333333333333333"),
        (0x43143ff3c1cb0959, "1424953923781206.2"),
    ];
    for &(bits, expected) in CASES {
        let value = Value::from(f64::from_bits(bits));
        assert_eq!(jcs::to_string(&value), expected, "bits {bits:016x}");
    }
}

#[test]
fn integers_beyond_2_pow_53_round_like_ecmascript() {
    // 2^53 + 1 is not representable as a double; ECMAScript prints 2^53.
    assert_eq!(
        jcs::to_string(&parse("9007199254740993")),
        "9007199254740992"
    );
    assert_eq!(jcs::to_string(&parse("1.0")), "1");
}

#[test]
fn control_characters_use_lowercase_unicode_escapes() {
    let value = Value::String("\u{0}\u{1f}\u{7f}\u{2028}".to_owned());
    // DEL (0x7f) and U+2028 are not control characters under JCS.
    assert_eq!(jcs::to_string(&value), "\"\\u0000\\u001f\u{7f}\u{2028}\"");
}

fn arb_json() -> impl Strategy<Value = Value> {
    // Integers stay within ±2^53 here: beyond that the reference
    // implementation and the RFC's double semantics are compared separately
    // (`integers_beyond_2_pow_53_round_like_ecmascript`).
    const MAX_SAFE: i64 = 1 << 53;
    let leaf = prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::Bool),
        (-MAX_SAFE..=MAX_SAFE).prop_map(Value::from),
        any::<f64>()
            .prop_filter("finite", |f| f.is_finite())
            .prop_map(Value::from),
        any::<String>().prop_map(Value::String),
    ];
    leaf.prop_recursive(4, 64, 8, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..8).prop_map(Value::Array),
            prop::collection::btree_map(any::<String>(), inner, 0..8)
                .prop_map(|m| Value::Object(m.into_iter().collect())),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// Agrees byte for byte with an independent RFC 8785 implementation.
    #[test]
    fn matches_reference_implementation(value in arb_json()) {
        let reference = serde_json_canonicalizer::to_vec(&value).expect("reference serializes");
        prop_assert_eq!(jcs::to_vec(&value), reference);
    }

    /// Canonical output is a fixed point: re-parsing and re-serializing it
    /// changes nothing.
    #[test]
    fn canonical_form_is_a_fixed_point(value in arb_json()) {
        let once = jcs::to_vec(&value);
        let reparsed: Value = serde_json::from_slice(&once).expect("canonical output parses");
        prop_assert_eq!(jcs::to_vec(&reparsed), once);
    }
}
