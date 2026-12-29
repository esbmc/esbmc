fn main() {
    let mut v: Vec<u32> = Vec::new();
    assert!(v.len() == 0);
    assert!(v.is_empty());
    v.push(70_000);
    assert!(v.len() == 1);
    assert!(!v.is_empty());
    assert!(v[0] == 70_000);
}
