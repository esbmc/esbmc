// THOROUGH: Z3 does not finish this fixture (#12719).
use std::collections::BinaryHeap;

fn main() {
    let mut h = BinaryHeap::new();
    h.push(2u8);
    h.push(5);
    h.push(3);
    assert!(h.len() == 3);
    assert!(h.peek() == Some(&5));
    assert!(h.pop() == Some(5));
    assert!(h.pop() == Some(2));
    assert!(h.pop() == Some(2));
    assert!(h.pop() == None);
}
