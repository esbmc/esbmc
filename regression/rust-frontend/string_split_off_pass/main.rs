fn main() {
    let mut s = String::from("a\u{e9}b");
    let tail = s.split_off(3);
    assert!(s == "a\u{e9}" && tail == "b");
}
