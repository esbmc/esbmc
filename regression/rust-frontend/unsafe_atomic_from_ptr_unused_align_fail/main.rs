use std::sync::atomic::AtomicU32;
fn main() {
    let mut bytes = [esbmc::any_u8(); 8];
    let p = (&raw mut bytes[1]) as *mut u32;
    let _a = unsafe { AtomicU32::from_ptr(p) };
}
