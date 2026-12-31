fn main() {
    let s = ["a", "b"].join("-");
    let p = s.as_ptr();
    drop(s);
    assert!(unsafe { *p } == b'a');
}
