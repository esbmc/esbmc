fn main() {
    // 2^128 does not fit a u128 (f64 holds it exactly).
    let x = 340282366920938463463374607431768211456.0f64;
    let r = unsafe { x.to_int_unchecked::<u128>() };
    let _ = r;
}
