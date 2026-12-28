fn main() {
    let mut s = String::from("abcdef");
    let it = s.drain(1..6);
    assert!(it.size_hint().0 == 5);
}
