fn main() {
    let b = esbmc::any_bool();
    let mut v = vec![None; 2];
    v.push(Some(b));
    v.insert(0, Some(true));
    assert!(v[0] == Some(true));
    assert!(v[2].is_none());
    assert!(v[3] == Some(b));
    v.shrink_to_fit();
    assert!(v.pop() == Some(Some(b)));
}
