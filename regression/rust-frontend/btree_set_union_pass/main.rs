use std::collections::BTreeSet;

fn check(x: u8, union: usize, difference: usize) {
    let a = BTreeSet::from([1u8]);
    let b = BTreeSet::from([x]);
    let mut both = a.union(&b);
    assert!(both.next() == Some(&x.min(1)));
    assert!(both.count() == union - 1);
    assert!(a.symmetric_difference(&b).count() == difference);
}

fn main() {
    match esbmc::any_u8() {
        0 => check(0, 2, 2),
        1 => check(1, 1, 0),
        _ => check(2, 2, 2),
    }
}
