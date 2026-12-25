fn main() {
    // The last two bytes of the second box are outside the allocation.
    let address = Box::into_raw(Box::new([1u16, 2, 3])).cast::<u16>();
    let p = &raw const address as *const Box<[u16; 2]>;
    let first = unsafe { std::ptr::read(p) };
    assert!(first[0] == 1);
    std::mem::forget(first);
    let address = address.wrapping_add(2);
    let p = &raw const address as *const Box<[u16; 2]>;
    let last = unsafe { p.read() };
    std::mem::forget(last);
}
