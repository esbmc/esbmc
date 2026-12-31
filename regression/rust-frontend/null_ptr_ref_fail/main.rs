fn main() {
    let p: *const u32 = std::ptr::null();
    let _r: &u32 = unsafe { &*p };
}
