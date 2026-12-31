fn main() {
    let mut a = [1u8, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let v = unsafe { *a.get_unchecked(i) };
    assert!(v as usize == i + 1);
    unsafe { *a.get_unchecked_mut(i) = 9 };
    assert!(a[i] == 9);
    let s: &[u8] = &a;
    let j = esbmc::any_usize();
    esbmc::assume(j <= 3);
    let tail = unsafe { s.get_unchecked(j..4) };
    assert!(tail.len() == 4 - j);
    let empty = unsafe { s.get_unchecked(4..4) };
    assert!(empty.len() == 0);
}
