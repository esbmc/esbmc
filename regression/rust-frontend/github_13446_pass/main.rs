fn main() {
    let x = esbmc::any_u32();
    let address = Box::into_raw(Box::new(x));
    let p = &raw const address as *const Box<u32>;
    let b = unsafe { p.read() };
    assert!(*b == x);
}
