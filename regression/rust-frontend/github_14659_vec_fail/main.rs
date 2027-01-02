// The buffer of a Vec<u8> has no alignment.
fn main() {
    let v: Vec<u8> = Vec::with_capacity(4);
    assert!(v.as_ptr() as usize % 2 == 0, "the buffer is aligned to 2");
}
