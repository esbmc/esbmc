fn main() {
    let mut v = [esbmc::any_i16(), esbmc::any_i16()];
    v.sort_unstable_by(|x, y| y.cmp(x));
    assert!(v[0] > v[1]);
}
