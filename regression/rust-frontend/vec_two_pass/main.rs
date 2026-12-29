fn main() {
    let mut v: Vec<u16> = Vec::new();
    v.push(300);
    v.push(500);
    assert!(v.len() == 2);
    assert!(v[0] == 300);
    assert!(v[1] == 500);
}
