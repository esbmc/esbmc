use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([("a\n", '\'')]);
    let s = format!("{map:?}");
    assert!(s == r#"{"a\n": '\''}"#);
}
