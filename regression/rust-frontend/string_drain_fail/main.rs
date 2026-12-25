fn main() {
    let mut s = String::from("abq");
    s.drain(0..2);
    assert!(s != "q");
}
