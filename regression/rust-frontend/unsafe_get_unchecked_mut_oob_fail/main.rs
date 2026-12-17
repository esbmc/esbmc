fn main() {
    let mut a = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    unsafe { *a.get_unchecked_mut(i) = 7 };
}
