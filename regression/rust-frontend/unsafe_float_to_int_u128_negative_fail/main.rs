fn main() {
    let x = -1.0f64;
    let r = unsafe { x.to_int_unchecked::<u128>() };
    let _ = r;
}
