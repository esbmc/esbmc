fn main() {
    let p: *const u32 = std::ptr::null();
    let _q = unsafe { p.add(1) };
}
