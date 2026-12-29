use std::collections::VecDeque;

fn main() {
    let mut d: VecDeque<u8> = VecDeque::new();
    d.push_back(1);
    d.pop_front();
    d.pop_front().unwrap();
}
