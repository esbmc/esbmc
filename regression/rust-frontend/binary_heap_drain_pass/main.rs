use std::collections::BinaryHeap;

fn main() {
    let a = esbmc::any_u8();
    let mut h = BinaryHeap::from(vec![a, 2]);
    let sum: u32 = h.drain().map(u32::from).sum();
    assert!(sum == a as u32 + 2);
    assert!(h.is_empty());
}
