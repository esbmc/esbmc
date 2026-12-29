fn main() {
    let a = esbmc::any_i16();
    let mut v: Vec<i16> = Vec::new();
    v.push(a);
    assert!(v.pop() == Some(a));
    assert!(v.pop() == None);
    assert!(v.is_empty());
}
