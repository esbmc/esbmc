fn main() {
    let v: Vec<u32> = Vec::with_capacity(1);
    let p = v.as_ptr().cast_mut();
    unsafe {
        // Dropping a `u32` reads nothing.
        std::ptr::drop_in_place(p);
        p.write(1);
        let x = p.read();
        assert!(x == x);
    }
}
