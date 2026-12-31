fn main() {
    let a = esbmc::any_i16();
    let text = a.to_string();
    assert!(text != "-30517");
}
