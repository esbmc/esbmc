use std::collections::VecDeque;

fn main() {
    let x = esbmc::any_u32();
    let mut v = VecDeque::new();
    v.push_front((0u8, x));
    for i in 1..5 {
        v.push_front((i, 0));
    }
    assert!(v[4].0 == 0);
    assert!(v[4].1 != 77777);
}
