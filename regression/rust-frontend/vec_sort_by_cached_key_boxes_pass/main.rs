// The boxes of the keys are freed, and each element is still owned once.
fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![Box::new(x), Box::new(y)];
    v.sort_by_cached_key(|b| Box::new(**b));
    assert!(*v[0] <= *v[1]);
    assert!(*v[0] == x || *v[0] == y);
}
