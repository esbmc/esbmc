fn main() {
    if esbmc::any_bool() {
        assert!("aba".replacen("a", "xy", 1) == "xyba");
    } else {
        assert!("aba".replacen("a", "xy", 0) == "aba");
    }
    assert!("aba".replacen("a", "", usize::MAX) == "b");
}
