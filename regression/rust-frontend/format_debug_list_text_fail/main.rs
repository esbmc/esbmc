fn main() {
    let s = format!("{:?}", ["a\n", "\"b"]);
    assert!(s == "[a\n, \"b]");
}
