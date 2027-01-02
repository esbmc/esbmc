use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([1u8, x]);
    let b = HashSet::from([2u8]);
    let mut n = 0;
    for k in a.union(&b) {
        assert!(a.contains(k) || b.contains(k));
        n += 1;
    }
    assert!(n == if x == 1 || x == 2 { 2 } else { 3 });
}
