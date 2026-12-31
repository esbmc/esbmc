fn main() {
    let a = esbmc::any_i8();
    let text = a.to_string();
    assert!(text.capacity() == text.len());
}
