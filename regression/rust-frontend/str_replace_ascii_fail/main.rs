fn main() {
    let s = if esbmc::any_bool() {
        "a-b".replace('-', "x")
    } else {
        "a+b".replace('-', "x")
    };
    assert!(s.as_bytes()[1] == b'+');
}
