use std::collections::BTreeMap;

fn main() {
    let map = BTreeMap::from([(1u8, 200u8)]);
    let s = format!("{map:?}");
    assert!(s == "{1: 200}");
    assert!(s.capacity() == 8);
}
