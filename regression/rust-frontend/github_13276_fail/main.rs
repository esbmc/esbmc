fn main() {
    let x = 5u32;
    let p = &raw const x as *mut u32;
    unsafe { *p = 6 };
    assert!(x == 6);
}
