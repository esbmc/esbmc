use std::collections::VecDeque;

fn main() {
    let x = esbmc::any_u8();
    let mut v = VecDeque::new();
    v.extend([Box::new(x), Box::new(2)]);
    let mut other = VecDeque::new();
    other.push_front(Box::new(3));
    v.append(&mut other);
    assert!(other.is_empty() && *v[2] == 3);
    let tail = v.split_off(1);
    assert!(tail.len() == 2 && *tail[0] == 2 && *v[0] == x && v.len() == 1);
    assert!(tail.clone() == tail);
}
