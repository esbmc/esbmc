use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([(1u8, [true])]);
    let s = format!("{map:#?}");
    assert!(s == "{\n    1:     [\n        true,\n    ],\n}");
}
