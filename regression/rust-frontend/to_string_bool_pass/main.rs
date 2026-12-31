fn main() {
    let b = esbmc::any_bool();
    let text = b.to_string();
    if b {
        assert!(text == "true");
    } else {
        assert!(text == "false");
    }
    assert!(text.capacity() == text.len());
}
