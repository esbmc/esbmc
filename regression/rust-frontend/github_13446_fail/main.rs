fn main() {
    let address = 8usize;
    let p = &raw const address as *const Box<u32>;
    // No allocation is at address 8.
    let b = unsafe { p.read() };
    std::mem::forget(b);
}
