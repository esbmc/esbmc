fn main() {
    let b: Box<[u32]> = Box::default();
    let c: Box<[u32]> = Box::from(&[0u32; 0][..]);
    assert!(!b.is_empty() && c.len() == 0);
}
