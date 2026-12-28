fn main() {
    let mut v = [esbmc::any_i8(), esbmc::any_i8(), esbmc::any_i8()];
    v.sort();
    assert!(v[0] < v[2]);
}
