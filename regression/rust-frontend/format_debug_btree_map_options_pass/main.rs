use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([(1u8, 2u8)]);
    let s = format!("{map:03?}");
    assert!(s == "{001: 002}");
}
