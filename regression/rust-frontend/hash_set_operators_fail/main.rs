use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([2, esbmc::any_u8()]);
    assert!((&a - &b).len() == 1);
}
