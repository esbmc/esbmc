use std::collections::HashMap;

// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p = &raw const m[&1] as usize;
    m.remove(&1);
    m.insert(2, 20);
    let q = &raw const m[&2] as usize;
    assert!(p != q);
}
