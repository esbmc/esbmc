fn main() {
    let mut v = vec![Some(1u8), None, Some(3)];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    let next = v[i + 1];
    v.insert(i, Some(9));
    assert!(v[i + 1] == next);
}
