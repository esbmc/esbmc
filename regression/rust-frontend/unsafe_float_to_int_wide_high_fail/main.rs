fn main() {
    // 2^32 does not fit a u32 (f64 holds it exactly).
    let x = 4294967296.0f64;
    let r = unsafe { x.to_int_unchecked::<u32>() };
    let _ = r;
}
