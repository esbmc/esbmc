fn main() {
    let x = esbmc::any_u32();
    let mut v: Vec<Option<u32>> = Vec::new();
    v.push(None);
    v.push(Some(x));
    assert!(v[0].is_none());
    assert!(v[1] == Some(x));
}
