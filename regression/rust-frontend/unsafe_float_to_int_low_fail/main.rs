fn main() {
    // -128.9 fits an i8; -129.0 does not.
    let x = esbmc::any_f32();
    esbmc::assume(x <= -129.0 && x > -200.0);
    let r = unsafe { x.to_int_unchecked::<i8>() };
    let _ = r;
}
