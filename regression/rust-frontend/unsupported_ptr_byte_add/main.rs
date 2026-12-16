fn main() {
    let a = [1u32, 2, 3];
    let p = a.as_ptr();
    let b = unsafe { p.byte_add(4) };
    assert!(unsafe { *b } == 2);
}
