fn main() {
    let n = esbmc::any_i128();
    let f = n as f64;
    assert!(n >= 0 || f <= 0.0);
    assert!(n <= 0 || f >= 0.0);
}
