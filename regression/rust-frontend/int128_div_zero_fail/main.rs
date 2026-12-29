fn main() {
    let d = esbmc::any_u128();
    esbmc::assume(d < 3);
    assert!(100u128 / d <= 100);
}
