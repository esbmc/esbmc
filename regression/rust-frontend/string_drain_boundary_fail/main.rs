fn main() {
    let mut s = String::from("a\u{e9}b");
    s.drain(..2);
}
