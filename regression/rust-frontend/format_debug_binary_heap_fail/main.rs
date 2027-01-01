use std::collections::BinaryHeap;

fn main() {
    let heap = BinaryHeap::from([1u8, 2]);
    let s = format!("{heap:?}");
    assert!(s == "[1, 2]");
}
