use std::collections::BTreeMap;
fn main() {
    let m: BTreeMap<u8, u8> = BTreeMap::new();
    let p = &raw const m;
    // The move may leave `n` where `m` was.
    let n = m;
    assert!(p != &raw const n);
}
