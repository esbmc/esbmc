fn main() {
    let a = esbmc::any_i8();
    let c = a.clamp(-5, 5);
    assert!(c < 5);
}
