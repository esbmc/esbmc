fn main() {
    let mut v = [esbmc::any_i8(), esbmc::any_i8()];
    v.sort_unstable_by_key(|x| x.unsigned_abs());
    assert!(v[0] <= v[1]);
}
