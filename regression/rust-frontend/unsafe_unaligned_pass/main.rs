fn main() {
    let mut a = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let v = unsafe { a.as_ptr().add(1).cast::<u32>().read_unaligned() };
    assert!(v == 0x0504_0302);
    let w = unsafe { a.as_ptr().cast::<i16>().add(0).read_unaligned() };
    assert!(w == 0x0201);
    unsafe { a.as_mut_ptr().add(3).cast::<u32>().write_unaligned(0xAABB_CCDD) };
    assert!(a == [1, 2, 3, 0xDD, 0xCC, 0xBB, 0xAA, 8]);
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let x = esbmc::any_u32();
    unsafe { a.as_mut_ptr().add(i).cast::<u32>().write_unaligned(x) };
    assert!(unsafe { a.as_ptr().add(i).cast::<u32>().read_unaligned() } == x);
}
