fn main() {
    let a = esbmc::any_i128();
    esbmc::assume(a > i128::MAX / 2);
    let b = a * 2;
    assert!(b > 0);
}
