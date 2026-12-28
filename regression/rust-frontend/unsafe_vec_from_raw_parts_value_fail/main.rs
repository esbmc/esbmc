fn main() {
    let a = [esbmc::any_u32(), esbmc::any_u32()];
    let mut v = vec![a[0], a[1]];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let w = unsafe { Vec::from_raw_parts(p, 1, 2) };
    assert!(w.len() == 1);
    assert!(w[0] == a[1]);
}
