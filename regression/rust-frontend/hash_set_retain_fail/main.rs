use std::collections::HashSet;

// esbmc-oracle: enclosure draws
fn main() {
    let mut s = HashSet::from([1u8, esbmc::any_u8()]);
    s.retain(|k| *k != 1);
    assert!(s.is_empty());
}
