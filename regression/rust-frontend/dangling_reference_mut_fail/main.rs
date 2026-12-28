fn main() {
    let mut good = 1u32;
    let mut slot = &mut good;
    unsafe { *(&raw mut slot as *mut usize) = 8 };
    let _r = slot;
}
