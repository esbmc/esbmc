// The array has no bytes to read.
fn main() {
    let a = [(); 4];
    let p = a.as_ptr() as *const u8;
    let y = unsafe { *p };
    assert!(y == y);
}
