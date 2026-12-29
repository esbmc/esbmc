fn main() {
    let mut v = vec![esbmc::any_u16(), 2];
    let p = v.as_mut_ptr() as *mut u8;
    std::mem::forget(v);
    let _w = unsafe { Vec::from_raw_parts(p, 4, 4) };
}
