use std::collections::BTreeMap;

fn main() {
    let (a, b) = (1u8, 1u8);
    let m = BTreeMap::from([(1u8, &raw const a)]);
    let n = BTreeMap::from([(1u8, &raw const b)]);
    assert!(m != n);
    assert!(m == m.clone());
}
