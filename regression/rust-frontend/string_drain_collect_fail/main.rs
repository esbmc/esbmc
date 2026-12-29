fn main() {
    let mut s = String::from("abcd");
    let taken: String = s.drain(1..3).collect();
    assert!(s == "ad");
    assert!(taken == "ad");
}
