use std::collections::BTreeMap;

fn main() {
    let x = esbmc::any_u8();
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, x);
    }
    // From the first leaf to the second, which ends the walk.
    let mut next = 3;
    for (k, v) in m.range(3..9) {
        assert!(*k == next && *v == x);
        next += 1;
    }
    assert!(next == 9);
    // The ends meet in the middle.
    let mut r = m.range_mut(4..8);
    assert!(r.next().unwrap().0 == &4 && r.next_back().unwrap().0 == &7);
    *r.next().unwrap().1 = 0;
    assert!(r.next_back().unwrap().0 == &6 && r.next().is_none() && r.next_back().is_none());
    assert!(m[&5] == 0 && m[&6] == x);
}
