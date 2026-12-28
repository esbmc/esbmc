fn main() {
    let mut v = vec![1u32];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    // Four times this capacity is 4 modulo 2^64.
    let _w = unsafe { Vec::from_raw_parts(p, 1, (1 << 62) + 1) };
}
