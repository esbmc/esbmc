use std::collections::VecDeque;

fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(5);
    v.push_back(Box::new(x));
    v.push_back(Box::new(2));
    v.push_front(Box::new(1));
    v.shrink_to(3);
    assert!(v.capacity() == 3 && *v[0] == 1 && *v[1] == x && *v[2] == 2);
}
