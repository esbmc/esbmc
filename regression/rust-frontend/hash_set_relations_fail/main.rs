use std::collections::HashSet;

fn main() {
    let a = HashSet::from([esbmc::any_u8()]);
    let b = HashSet::from([1u8, 2]);
    assert!(a.is_disjoint(&b));
}
