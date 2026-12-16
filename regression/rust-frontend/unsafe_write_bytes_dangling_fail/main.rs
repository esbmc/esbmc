fn dangling() -> *mut u32 {
    let mut x = 7u32;
    &raw mut x
}

fn main() {
    let p = dangling();
    unsafe { core::ptr::write_bytes(p, 0, 1) };
}
