fn main() {
    let x = esbmc::any_f64();
    let a = [x, 1.5];
    let s: &[f64] = &a;
    assert!((s == s) == (x == x));
    let p = [0.0f64];
    let n = [-0.0f64];
    let q: &[f64] = &p;
    let m: &[f64] = &n;
    assert!(q == m);
}
