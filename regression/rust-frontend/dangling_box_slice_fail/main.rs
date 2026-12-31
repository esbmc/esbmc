fn main() {
    let mut b: Box<[u16]> = Box::new([1, 2, 3]);
    // Three elements from the second one on.
    unsafe {
        let data = (&raw const b as *const *mut u16).read();
        *(&raw mut b as *mut *mut u16) = data.wrapping_add(1);
    }
    let c = b;
    std::mem::forget(c);
}
