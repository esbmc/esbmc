fn main() {
    let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let v = unsafe { a.as_ptr().add(1).cast::<u32>().read_unaligned() };
    assert!(v == 0x0203_0405);
}
