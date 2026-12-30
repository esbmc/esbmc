use std::collections::VecDeque;

// The element at the start of the wrapped buffer moves when it grows.
fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(3);
    v.push_back(Box::new(x));
    v.push_front(Box::new(0));
    v.push_front(Box::new(1));
    v.push_back(Box::new(2));
    assert!(v.len() == 4);
    assert!(*v[2] != 42);
}
