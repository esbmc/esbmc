use std::collections::VecDeque;

// `insert` and `remove` shift several elements by one place, so the ranges overlap.
fn main() {
    let x = esbmc::any_u32();
    let mut v = VecDeque::with_capacity(8);
    for i in 0..7u8 {
        v.push_back((i, x));
    }
    v.insert(3, (9, 0));
    assert!(v[0].0 == v[1].0 || v[1].1 != 77777);
}
