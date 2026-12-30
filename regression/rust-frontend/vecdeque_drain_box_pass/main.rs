use std::collections::VecDeque;

// `drain` drops what it did not yield and closes the gap in the wrapped buffer.
fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(4);
    v.push_back(Box::new(1));
    v.push_back(Box::new(x));
    v.push_front(Box::new(2));
    v.push_front(Box::new(3));
    let first = v.drain(1..3).next();
    assert!(*first.unwrap() == 2);
    assert!(v.len() == 2 && *v[0] == 3 && *v[1] == x);
}
