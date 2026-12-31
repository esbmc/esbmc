fn main() {
    let mut v = vec![esbmc::any_u32(), 2, 3];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let w = unsafe { Vec::from_raw_parts(p, 3, 3) };
    let x = unsafe { Vec::from_raw_parts(p, 3, 3) };
    drop(w);
    drop(x);
}
