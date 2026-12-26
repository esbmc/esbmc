fn main() {
    let mut a = [esbmc::any_u32(), 2];
    let _w = unsafe { Vec::from_raw_parts(a.as_mut_ptr(), 2, 2) };
}
