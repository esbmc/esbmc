fn main() {
    let a = [0u8; 8];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    let v = unsafe { a.as_ptr().add(i).cast::<u32>().read_unaligned() };
    assert!(v == 0);
}
