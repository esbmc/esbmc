fn main() {
    let mut s = String::from("a\u{e9}b");
    let tail = s.split_off(2);
    assert!(tail.len() == 2);
}
