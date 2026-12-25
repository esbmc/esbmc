fn main() {
    let mut v = vec![1u8, esbmc::any_u8(), 3];
    assert!(v.drain(1..).next() != Some(77));
}
