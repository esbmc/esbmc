fn main() {
    let mut v = vec![esbmc::any_u32(), 2, 3];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let n = if esbmc::any_bool() { 3 } else { 4 };
    let _w = unsafe { Vec::from_raw_parts(p, 3, n) };
}
