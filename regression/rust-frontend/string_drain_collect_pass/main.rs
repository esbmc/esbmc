fn main() {
    let mut s = String::from("abcd");
    let back: String = s.drain(1..3).rev().collect();
    assert!(back == "cb");
    assert!(s == "ad");
    let chars: Vec<char> = s.drain(..).collect();
    assert!(chars == ['a', 'd']);
    assert!(s.is_empty());
}
