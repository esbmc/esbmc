use std::collections::BinaryHeap;

fn main() {
    let mut heap = BinaryHeap::new();
    heap.push(9);
    heap.push(esbmc::any_u8());
    for x in &heap {
        assert!(*x != 7);
    }
}
