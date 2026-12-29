fn main() {
    let (start, end) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(start <= end && end <= 3);
    let mut v = vec![10u8, 11, 12];
    v.drain(start..end);
    assert!(v.len() == 3 - (end - start));
    let i = esbmc::any_usize();
    esbmc::assume(i < v.len());
    assert!(v[i] as usize == 10 + if i < start { i } else { i + end - start });
}
