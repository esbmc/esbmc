fn main() {
    let mut v = vec![esbmc::any_u32(), 2];
    let p = v.as_mut_ptr();
    drop(v);
    let _w = unsafe { Vec::from_raw_parts(p, 0, 2) };
}
