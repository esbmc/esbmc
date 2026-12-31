fn main() {
    let x = esbmc::any_i128();
    esbmc::assume(x < 0);
    assert!(x > i128::MIN / 2);
}
