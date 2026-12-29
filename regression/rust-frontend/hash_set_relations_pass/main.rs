use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let a = HashSet::from([x]);
    let b = HashSet::from([1u8, 2]);
    assert!(a.is_subset(&b) == (x == 1 || x == 2));
    assert!(a.is_disjoint(&b) != a.is_subset(&b));
    assert!(b.is_superset(&a) == a.is_subset(&b) && !b.is_subset(&a));
    assert!(b == HashSet::from([2, 1]) && a != b);
    let none = HashSet::new();
    assert!(none.is_subset(&a) && none.is_disjoint(&none));
}
