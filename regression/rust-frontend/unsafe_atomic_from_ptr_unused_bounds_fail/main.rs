use std::sync::atomic::AtomicU32;
fn main() {
    let mut byte = esbmc::any_u8();
    let p = (&raw mut byte) as *mut u32;
    let _a = unsafe { AtomicU32::from_ptr(p) };
}
