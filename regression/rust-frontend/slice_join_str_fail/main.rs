fn main() {
    let parts = ["a", "b"];
    let s = if esbmc::any_bool() {
        parts.join("-")
    } else {
        parts.join("12345")
    };
    assert!(s.as_bytes()[s.len() - 2] == b'-');
}
