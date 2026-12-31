fn main() {
    let mut s = String::new();
    assert!(s.is_empty());
    assert!(s.len() == 0);
    s.push('a');
    assert!(!s.is_empty());
    assert!(s.len() == 1);
    let t = String::new();
    assert!(t.len() == 0);
}
