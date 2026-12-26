use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([1u8, x]);
    let b = HashSet::from([2u8, 3]);
    let mut both = a.intersection(&b);
    assert!(both.next() == if x == 2 || x == 3 { Some(&x) } else { None });
    assert!(both.next().is_none());
}
