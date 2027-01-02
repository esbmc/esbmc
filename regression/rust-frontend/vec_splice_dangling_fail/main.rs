fn main() {
    let mut v = vec![1u8, 2];
    let p = v.as_ptr();
    v.splice(..1, [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    assert!(unsafe { *p } == 3);
}
