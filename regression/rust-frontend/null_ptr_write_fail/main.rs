fn main() {
    let q: *mut u32 = std::ptr::null_mut();
    unsafe { *q = 1 };
}
