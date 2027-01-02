fn main() {
    let mut s = String::from("ab");
    let p = s.as_ptr();
    s.replace_range(..1, "0123456789");
    assert!(unsafe { *p } == b'0');
}
