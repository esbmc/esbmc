fn main() {
    let address = 4usize;
    let p = &raw const address as *const Box<[u64; 0]>;
    let b = unsafe { p.read() };
    std::mem::forget(b);
}
