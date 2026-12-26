// A fill of zero-sized elements still needs an aligned pointer.
fn main() {
    let mut x = [0u32; 2];
    let p = (&raw mut x as *mut u8).wrapping_add(1);
    unsafe { std::ptr::write_bytes(p as *mut [u32; 0], 1, 3) };
}
