use std::collections::VecDeque;

// `insert` moves the elements in front of the new one, across the end of the buffer.
fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(4);
    v.push_back(Box::new(1));
    v.push_back(Box::new(2));
    v.push_front(Box::new(0));
    v.insert(1, Box::new(x));
    assert!(*v[1] == 1);
}
