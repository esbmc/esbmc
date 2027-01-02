use std::collections::VecDeque;

fn main() {
    let mut d: VecDeque<u8> = VecDeque::with_capacity(2);
    d.push_back(1);
    d.push_back(2);
    d.push_front(0);
    assert!(d[1] == 2);
}
