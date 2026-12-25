// `ptr::swap` rejects null, also when a wrapping offset reached it.
fn main() {
    let mut z = [0u32; 0];
    let mut x = 5u32;
    let p = &raw mut x;
    let q = p.wrapping_sub(p.addr() / 4) as *mut [u32; 0];
    unsafe { std::ptr::swap(&raw mut z, q) };
}
