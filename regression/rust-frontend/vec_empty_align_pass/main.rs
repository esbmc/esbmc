// The pointer of a vector that has not allocated is aligned for its elements.
fn main() {
    let v: Vec<u32> = Vec::new();
    let w: Vec<u64> = Vec::new();
    assert!(v.as_ptr() as usize % 4 == 0 && w.as_ptr() as usize % 8 == 0);
}
