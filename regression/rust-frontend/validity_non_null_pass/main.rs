use std::ptr::NonNull;

fn main() {
    let address = esbmc::any_usize();
    esbmc::assume(address != 0);
    let p = &raw const address as *const NonNull<u32>;
    let r = unsafe { p.read() };
    assert!(r.as_ptr() as usize == address);
}
