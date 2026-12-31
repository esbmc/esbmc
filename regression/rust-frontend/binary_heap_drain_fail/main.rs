use std::collections::BinaryHeap;

fn main() {
    let mut h = BinaryHeap::from(vec![esbmc::any_u8(), 2]);
    assert!(h.drain().next() != Some(77));
}
