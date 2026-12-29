fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x < (1u128 << 53));
    assert!((x as f64) as u128 == x + 1);
}
