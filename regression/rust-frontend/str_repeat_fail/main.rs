fn main() {
    let s = if esbmc::any_bool() {
        "ab".repeat(3)
    } else {
        "ab".repeat(2)
    };
    assert!(s.as_bytes()[5] == b'b');
}
