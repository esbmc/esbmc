use std::collections::VecDeque;

// The second half of a wrapped ring holds the zero.
fn main() {
    let mut d = VecDeque::new();
    d.push_back(esbmc::any_u8());
    d.push_front(1);
    for x in &d {
        assert!(*x != 0);
    }
}
