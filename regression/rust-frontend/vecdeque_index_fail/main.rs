use std::collections::VecDeque;

fn main() {
    let mut d: VecDeque<u8> = VecDeque::new();
    d.push_back(1);
    d.push_front(2);
    let i = esbmc::any_u8() as usize;
    assert!(d[i] != 0);
}
