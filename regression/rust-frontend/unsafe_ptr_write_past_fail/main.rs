fn main() {
    let mut a = [0u32; 4];
    let p = &raw mut a as *mut u32;
    unsafe { core::ptr::write(p.add(4), 1) };
}
