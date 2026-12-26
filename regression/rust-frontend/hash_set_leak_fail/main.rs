use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8]);
    let b = HashSet::from([2u8]);
    std::mem::forget(&a | &b);
}
