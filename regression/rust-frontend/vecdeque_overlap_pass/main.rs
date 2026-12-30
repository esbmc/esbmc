use std::collections::VecDeque;

// `insert` and `remove` shift several elements by one place, so the ranges overlap.
fn main() {
    let x = esbmc::any_u32();
    let mut v = VecDeque::with_capacity(8);
    for i in 0..7u8 {
        v.push_back((i, x));
    }
    v.insert(3, (9, 0));
    assert!(v[0].0 == 0 && v[1].0 == 1 && v[2] == (2, x) && v[3] == (9, 0) && v[4] == (3, x));
    assert!(v.remove(5) == Some((4, x)));
    assert!(v[4] == (3, x) && v[5] == (5, x) && v[6] == (6, x) && v.len() == 7);
    // Up by one place: the last element has to move first.
    v.insert(4, (8, 1));
    assert!(v[4] == (8, 1) && v[5] == (3, x) && v[6] == (5, x) && v[7] == (6, x));
}
