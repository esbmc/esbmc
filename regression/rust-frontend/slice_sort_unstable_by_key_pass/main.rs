fn main() {
    let mut v = [esbmc::any_i8(), esbmc::any_i8(), esbmc::any_i8()];
    v.sort_unstable_by_key(|x| x.unsigned_abs());
    assert!(v[0].unsigned_abs() <= v[1].unsigned_abs());
    assert!(v[1].unsigned_abs() <= v[2].unsigned_abs());
}
