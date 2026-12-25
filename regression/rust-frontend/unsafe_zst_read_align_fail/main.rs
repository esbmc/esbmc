// esbmc#13280: reading a `[u32; 0]` needs an aligned pointer.
fn main() {
    let mut a = [0u32; 2];
    let p = unsafe { a.as_mut_ptr().byte_add(1) } as *mut [u32; 0];
    unsafe { p.read() };
}
