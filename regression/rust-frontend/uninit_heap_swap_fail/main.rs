fn main() {
    let v: Vec<u32> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        p.write(1);
        std::ptr::swap(p, p.add(1));
        // Element 0 now holds what element 1 did: nothing.
        let x = p.read();
        assert!(x == x);
    }
}
