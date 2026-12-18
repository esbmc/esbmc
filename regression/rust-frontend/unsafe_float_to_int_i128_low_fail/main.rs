fn main() {
    // The double below -2^127 is -2^127 - 2^75.
    let x = -170141183460469231731687303715884105728.0f64 - 37778931862957161709568.0;
    let r = unsafe { x.to_int_unchecked::<i128>() };
    let _ = r;
}
