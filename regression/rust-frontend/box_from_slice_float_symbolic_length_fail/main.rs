fn main() {
    let n = esbmc::any_usize();
    let (i, j) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(n <= 1 << 20 && i < n && j < n);
    let x = esbmc::any_f32();
    let mut v = vec![0u32; n];
    v[j] = x.to_bits();
    let s = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f32, n) };
    let r: Box<[f32]> = Box::from(s);
    assert!(r.len() == n);
    let expected = if i == j { x } else { 0.0 };
    assert!(r[i] != expected || x.is_nan());
}
