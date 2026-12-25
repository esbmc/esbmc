fn five() -> *const u32 {
    &5
}
fn main() {
    let p = five() as *mut u32;
    unsafe { *p = 6 };
}
