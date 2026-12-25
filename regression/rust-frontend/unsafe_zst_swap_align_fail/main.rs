// esbmc#13280: `ptr::swap` needs both pointers aligned, also of size zero.
fn main() {
    let mut a = [0u32; 2];
    let p = unsafe { a.as_mut_ptr().byte_add(1) } as *mut [u32; 0];
    let mut z = [0u32; 0];
    unsafe { std::ptr::swap(p, &raw mut z) };
}
