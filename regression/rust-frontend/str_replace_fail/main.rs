fn main() {
    let s = if esbmc::any_bool() {
        "axb".replace("-", "::")
    } else {
        "a-b".replace("-", "::")
    };
    assert!(s.len() == 3);
}
