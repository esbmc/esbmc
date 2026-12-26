fn main() {
    let v: Vec<u32> = Vec::with_capacity(1);
    let p = v.as_ptr().cast_mut();
    unsafe {
        let bytes = p as *mut u8;
        bytes.write(1);
        bytes.add(1).write(2);
        bytes.add(2).write(3);
        // Byte 3 was never written.
        let x = p.read();
        assert!(x == x);
    }
}
