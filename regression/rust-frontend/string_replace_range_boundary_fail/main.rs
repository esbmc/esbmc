fn main() {
    let mut s = String::from("a\u{e9}b");
    s.replace_range(..2, "x");
}
