fn main() {
    let mut v = [esbmc::any_i8(), esbmc::any_i8(), esbmc::any_i8()];
    v.sort_unstable();
    assert!(v[0] < v[2]);
}
