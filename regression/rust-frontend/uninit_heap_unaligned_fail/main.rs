fn main() {
    let v: Vec<u8> = Vec::with_capacity(5);
    let p = v.as_ptr().cast_mut();
    unsafe {
        (p.add(1) as *mut u16).write_unaligned(0x0201);
        assert!(p.add(2).read() == 2);
        // Byte 3 was never written.
        let x = (p.add(2) as *const u16).read_unaligned();
        assert!(x == x);
    }
}
