fn main() {
    let a = esbmc::any_u8();
    assert_eq!(a, a, "a is {}", a);
}
