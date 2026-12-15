fn main() {
    let x = esbmc::any_i8();
    let a = [x, -2, 3];
    let b = [-128i8, -2, 3];
    assert_ne!(a, b);
}
