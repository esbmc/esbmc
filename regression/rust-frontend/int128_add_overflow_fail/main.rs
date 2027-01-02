fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x > u128::MAX - 5);
    let y = x + 6;
    assert!(y >= x);
}
