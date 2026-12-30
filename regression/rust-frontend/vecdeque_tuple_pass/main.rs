use std::collections::VecDeque;

// Elements that are not integers, without drop glue.
fn main() {
    let x = esbmc::any_u32();
    let mut v = VecDeque::new();
    for i in 0..5 {
        v.push_front((i as u8, x));
    }
    assert!(v[0] == (4, x) && v[3] == (1, x) && v[4] == (0, x));

    let mut o = VecDeque::with_capacity(2);
    o.push_back(Some('a'));
    o.push_front(None);
    o.push_back(Some('b'));
    assert!(o[0].is_none() && o[1] == Some('a') && o[2] == Some('b'));
}
