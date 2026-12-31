use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([x]);
    let mut n = 0;
    for k in a.symmetric_difference(&b) {
        assert!(a.contains(k) != b.contains(k));
        n += 1;
    }
    assert!(n == if x == 1 || x == 2 { 1 } else { 3 });
}
