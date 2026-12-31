use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([2, x]);
    assert!((&a & &b).len() == if x == 1 { 2 } else { 1 });
    assert!((&a | &b).contains(&x));
    assert!((&a - &b).contains(&1) == (x != 1));
    let one = &a ^ &b;
    assert!(!one.contains(&2) && one.contains(&x) == (x != 1 && x != 2));
}
