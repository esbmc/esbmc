use std::collections::HashSet;

// esbmc-oracle: enclosure draws
fn main() {
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([esbmc::any_u8()]);
    for k in a.symmetric_difference(&b) {
        assert!(!b.contains(k));
    }
}
