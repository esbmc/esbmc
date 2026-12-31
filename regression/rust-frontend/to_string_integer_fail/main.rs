fn main() {
    let a = esbmc::any_i8();
    assert!(a.to_string().len() < 4);
}
