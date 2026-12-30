use std::collections::VecDeque;

fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::with_capacity(4);
    v.push_back(Box::new(1));
    v.push_back(Box::new(2));
    v.push_front(Box::new(0));
    v.insert(1, Box::new(x));
    assert!(*v[0] == 0 && *v[1] == x && *v[2] == 1 && *v[3] == 2);
    assert!(*v.remove(2).unwrap() == 1);
    assert!(*v[1] == x && *v[2] == 2 && v.len() == 3);
    assert!(v.remove(3).is_none());
}
