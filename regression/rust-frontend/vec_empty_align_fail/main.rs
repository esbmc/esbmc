// The pointer of an empty vector is aligned for its elements and no more.
fn main() {
    let v: Vec<u32> = Vec::new();
    assert!(v.as_ptr() as usize % 8 == 0);
}
