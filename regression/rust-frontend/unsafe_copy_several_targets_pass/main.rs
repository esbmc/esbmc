fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 16);
    let j = esbmc::any_usize();
    esbmc::assume(j < n);
    let (first, second) = (esbmc::any_bool(), esbmc::any_bool());
    let (mut s1, s2) = (vec![0u8; n], vec![0u8; n]);
    let (mut d1, mut d2) = (vec![0u8; n], vec![0u8; n]);
    s1[j] = 7;
    let src = if first { s1.as_ptr() } else { s2.as_ptr() };
    let dst = if second { d1.as_mut_ptr() } else { d2.as_mut_ptr() };
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n) };
    let expected = if first { 7 } else { 0 };
    assert!(d1[j] == if second { expected } else { 0 });
    assert!(d2[j] == if second { 0 } else { expected });
}
