fn main() {
    let p: *const u32 = std::ptr::null();
    let _v = unsafe { p.read() };
}
