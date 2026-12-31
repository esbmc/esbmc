fn main() {
    let v: Vec<u32> = Vec::with_capacity(2);
    let p = v.as_ptr().cast_mut();
    unsafe {
        p.add(1).write(1);
        std::ptr::swap(p, p.add(1));
        // Element 1 now holds what element 0 did: nothing.
        let x = p.add(1).read();
        assert!(x == x);
    }
}
