fn main() {
    let mut s = String::from("abcd");
    let it = s.drain(1..3);
    let rest: &str = it.as_ref();
    assert!(rest == "bc");
}
