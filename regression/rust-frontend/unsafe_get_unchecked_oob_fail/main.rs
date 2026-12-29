fn main() {
    let a = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let v = unsafe { *a.get_unchecked(i) };
    assert!(v != 0);
}
