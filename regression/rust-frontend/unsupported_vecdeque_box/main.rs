use std::collections::VecDeque;

fn main() {
    let mut v = VecDeque::new();
    v.push_back(Box::new(1u8));
    assert!(*v[0] == 1);
}
