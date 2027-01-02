use std::rc::Rc;

fn main() {
    let n = esbmc::any_usize();
    let (i, j) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(n <= 1 << 20 && i < n && j < n);
    let x = esbmc::any_f64();
    let mut v = vec![0u64; n];
    v[j] = x.to_bits();
    let s = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f64, n) };
    let r: Rc<[f64]> = Rc::from(s);
    assert!(r.len() == n);
    let expected = if i == j { x } else { 0.0 };
    assert!(r[i] != expected || x.is_nan());
}
