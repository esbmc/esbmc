fn main() {
    // -0.9 truncates to 0, but -1.0 does not fit a u32.
    let x = esbmc::any_f64();
    esbmc::assume(x <= -1.0 && x > -2.0);
    let r = unsafe { x.to_int_unchecked::<u32>() };
    let _ = r;
}
