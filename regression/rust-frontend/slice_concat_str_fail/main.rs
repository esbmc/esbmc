fn main() {
    let s = if esbmc::any_bool() {
        ["ab", "c"].concat()
    } else {
        ["d", "", "ef"].concat()
    };
    assert!(s.as_bytes()[1] == b'b');
}
