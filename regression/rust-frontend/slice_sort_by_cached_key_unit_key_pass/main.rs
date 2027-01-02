// Equal keys keep the order of the elements.
fn main() {
    let x = esbmc::any_u8();
    let mut v = [x, 7];
    v.sort_by_cached_key(|_| ());
    assert!(v[0] == x && v[1] == 7);
}
