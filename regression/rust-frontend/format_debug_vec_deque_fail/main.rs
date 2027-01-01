use std::collections::VecDeque;

fn main() {
    let mut d = VecDeque::new();
    d.push_back(1u8);
    d.push_front(2);
    let s = format!("{d:?}");
    assert!(s == "[1, 2]");
}
