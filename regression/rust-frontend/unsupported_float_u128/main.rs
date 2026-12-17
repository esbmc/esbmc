fn main() {
    let x = esbmc::any_u128();
    let f = x as f64;
    assert!(f >= 0.0);
}
