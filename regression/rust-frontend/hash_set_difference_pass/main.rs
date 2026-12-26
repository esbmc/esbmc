use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([1u8, x]);
    let b = HashSet::from([2u8]);
    let n = a.difference(&b).count();
    assert!(n == if x == 1 || x == 2 { 1 } else { 2 });
}
