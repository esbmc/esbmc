fn main() {
    let len = esbmc::any_usize();
    esbmc::assume(len == 3 || len == 4);
    let mut boxed: Box<[u8]> = Box::new([1, 2, 3, 4]);
    let slot = (&raw mut boxed).cast::<*mut [u8]>();
    unsafe {
        let first = slot.read().cast::<u8>();
        slot.write(std::ptr::slice_from_raw_parts_mut(first, len));
    }
    assert!(boxed[2] == 3);
}
