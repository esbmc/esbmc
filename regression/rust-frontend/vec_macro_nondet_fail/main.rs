fn main() {
    let n = esbmc::any_i8();
    let v = vec![n; 3];
    assert!(v[2] == n);
    assert!(v[0] != -1);
}
