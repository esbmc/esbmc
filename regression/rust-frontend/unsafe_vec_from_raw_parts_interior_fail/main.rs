fn main() {
    let mut v = vec![esbmc::any_u32(), 2, 3];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    let _w = unsafe { Vec::from_raw_parts(p.add(1), 2, 2) };
}
