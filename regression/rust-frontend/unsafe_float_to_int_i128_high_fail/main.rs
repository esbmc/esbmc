fn main() {
    // 2^127 does not fit an i128.
    let x = 170141183460469231731687303715884105728.0f32;
    let r = unsafe { x.to_int_unchecked::<i128>() };
    let _ = r;
}
