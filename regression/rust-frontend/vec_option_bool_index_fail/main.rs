fn main() {
    let v: Vec<Option<bool>> = vec![None, Some(true)];
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    assert!(v[n].is_some() || n == 0);
}
