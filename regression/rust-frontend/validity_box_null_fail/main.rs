fn main() {
    let address = 0usize;
    let p = &raw const address as *const Box<u32>;
    let b = unsafe { p.read() };
    std::mem::forget(b);
}
