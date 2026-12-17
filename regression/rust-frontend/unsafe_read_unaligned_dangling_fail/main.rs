fn main() {
    let p: *const u8 = {
        let x = [0u8; 4];
        x.as_ptr()
    };
    let v = unsafe { p.cast::<u32>().read_unaligned() };
    assert!(v == 0);
}
