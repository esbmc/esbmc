fn main() {
    let x = esbmc::any_u128();
    let y = x + 1;
    assert!(y > x);
}
