fn main() {
    let address = Box::into_raw(Box::new([1u32, 2])).wrapping_byte_add(2);
    let p = &raw const address as *const Box<u32>;
    let b = unsafe { p.read() };
    std::mem::forget(b);
}
