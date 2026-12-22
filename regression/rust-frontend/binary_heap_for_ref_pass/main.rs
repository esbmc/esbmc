use std::collections::BinaryHeap;

// `for x in &heap` visits every element and leaves the heap usable.
fn main() {
    let a = esbmc::any_u8();
    let mut heap = BinaryHeap::new();
    heap.push(a);
    heap.push(3);
    let mut sum = 0u16;
    for x in &heap {
        sum += *x as u16;
    }
    assert!(sum == a as u16 + 3);
    assert!(heap.len() == 2);
}
