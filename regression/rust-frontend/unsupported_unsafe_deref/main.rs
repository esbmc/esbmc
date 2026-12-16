fn main() {
    let x = 5u8;
    let p = &raw const x;
    let y = unsafe { *p };
    assert!(y == 5);
}
