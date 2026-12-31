use std::collections::VecDeque;

fn main() {
    let mut v = VecDeque::with_capacity(2);
    v.push_back(Box::new(esbmc::any_u8()));
    v.push_front(Box::new(1));
    v.push_back(Box::new(2));
    v.pop_front();
    assert!(v.len() == 2);
}
