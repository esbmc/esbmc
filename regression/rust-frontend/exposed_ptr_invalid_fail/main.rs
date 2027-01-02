fn main() {
    let p = 0x1234usize as *mut i32;
    unsafe { *p = 1 };
}
