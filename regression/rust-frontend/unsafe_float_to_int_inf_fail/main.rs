fn main() {
    let x = f64::INFINITY;
    let r = unsafe { x.to_int_unchecked::<i64>() };
    let _ = r;
}
