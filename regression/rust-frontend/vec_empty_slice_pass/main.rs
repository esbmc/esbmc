fn main() {
    let v: Vec<u32> = Vec::new();
    let s: &[u32] = &v;
    assert!(s.len() == 0);
    assert!(s.is_empty());
}
