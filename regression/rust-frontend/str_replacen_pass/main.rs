fn main() {
    let s = if esbmc::any_bool() {
        "aba".replacen("a", "xy", 1)
    } else {
        "aba".replacen("a", "xy", 0)
    };
    assert!(s == "xyba" || s == "aba");
    assert!("aba".replacen("a", "", usize::MAX) == "b");
}
