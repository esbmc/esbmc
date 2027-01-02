fn main() {
    let mut a = [0u8; 8];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    unsafe { a.as_mut_ptr().add(i).cast::<u32>().write_unaligned(1) };
    assert!(a[0] == 0 || a[0] == 1);
}
