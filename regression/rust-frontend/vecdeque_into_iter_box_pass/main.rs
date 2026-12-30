use std::collections::VecDeque;

fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(2);
    v.push_back(Box::new(x));
    v.push_front(Box::new(2));
    v.push_back(Box::new(3));
    let mut iter = v.into_iter();
    assert!(*iter.next().unwrap() == 2);
    assert!(*iter.next_back().unwrap() == 3);
}
