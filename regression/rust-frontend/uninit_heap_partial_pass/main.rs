fn main() {
    let v: Vec<u32> = Vec::with_capacity(1);
    let p = v.as_ptr().cast_mut();
    unsafe {
        let bytes = p as *mut u8;
        bytes.write(1);
        bytes.add(1).write(2);
        bytes.add(2).write(3);
        bytes.add(3).write(4);
        assert!(p.read() == 0x04030201);
    }
}
