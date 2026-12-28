fn main() {
    let sep = if esbmc::any_bool() { "-" } else { "12345" };
    let s = ["a", "b"].join(sep);
    assert!(s.as_bytes()[s.len() - 2] == b'-');
}
