use std::collections::VecDeque;
fn main() {
    let x = esbmc::any_u8();
    let mut v: VecDeque<Box<u8>> = VecDeque::with_capacity(4);
    v.push_back(Box::new(x));
    v.push_back(Box::new(2));
    v.push_front(Box::new(3));
    v.rotate_left(1);
    assert!(*v[0] == x && *v[2] == 3);
    v.swap(0, 2);
    assert!(*v[0] == 3 && *v[2] == x);
    v.reserve(9);
    assert!(*v[1] == 2 && v.contains(&Box::new(3)));
}
