fn main() {
    let address = Box::into_raw(Box::new(7u32));
    drop(unsafe { Box::from_raw(address) });
    let p = &raw const address as *const Box<u32>;
    let b = unsafe { p.read() };
    std::mem::forget(b);
}
