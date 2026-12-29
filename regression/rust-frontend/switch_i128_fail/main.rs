fn main() {
    let x = esbmc::any_i128();
    esbmc::assume(x < 0);
    let r = match x {
        i128::MIN => 1u8,
        _ => 0,
    };
    assert!(r == 0);
}
