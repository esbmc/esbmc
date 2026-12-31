use std::collections::HashSet;

// esbmc-oracle: enclosure draws
fn main() {
    let a = HashSet::from([1u8, esbmc::any_u8()]);
    let b = HashSet::from([2u8]);
    assert!(a.union(&b).count() == 3);
}
