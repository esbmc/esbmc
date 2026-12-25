fn main() {
    let good = 1u32;
    let mut r = &good;
    let p = Box::into_raw(Box::new(7u32));
    unsafe { *(&raw mut r as *mut *const u32) = p };
    drop(unsafe { Box::from_raw(p) });
    let _s = r;
}
