fn main() {
    let s = "abcabc";
    // The last 'b' is at 4, not at 1.
    assert_eq!(s.rfind('b'), Some(1));
}
