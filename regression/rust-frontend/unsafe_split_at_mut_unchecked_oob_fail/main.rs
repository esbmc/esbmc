fn main() {
    let mut a = [1u8, 2, 3, 4];
    let m = esbmc::any_usize();
    esbmc::assume(m <= 5);
    let (l, _) = unsafe { a.split_at_mut_unchecked(m) };
    assert!(l.len() == m);
}
