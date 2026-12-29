fn main() {
    assert!("abc" < "abcd");
    assert!("abd" > "abcd");
    assert!("" < "a");
    assert!("b" > "abc");
    assert!("abc" <= "abc");
    assert!(!("abc" < "abc"));
}
