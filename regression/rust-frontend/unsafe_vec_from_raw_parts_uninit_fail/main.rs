fn main() {
    let mut v: Vec<u32> = Vec::with_capacity(2);
    v.push(esbmc::any_u32());
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let w = unsafe { Vec::from_raw_parts(p, 2, 2) };
    let x = w[1];
    assert!(x == x);
}
