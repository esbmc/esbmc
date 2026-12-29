fn main() {
    // The float just below -2^63 is -2^63 - 2048: its truncation is below i64::MIN.
    let x = -9223372036854777856.0f64;
    let r = unsafe { x.to_int_unchecked::<i64>() };
    let _ = r;
}
