// The boxes of the keys are freed.
fn main() {
    let mut v = vec![esbmc::any_u8(), 9];
    v.sort_by_cached_key(|x| Box::new(*x));
    assert!(v[0] <= v[1]);
}
