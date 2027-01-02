fn main() {
    let p = std::ptr::null_mut::<u32>();
    let _w = unsafe { Vec::from_raw_parts(p, 0, 0) };
}
