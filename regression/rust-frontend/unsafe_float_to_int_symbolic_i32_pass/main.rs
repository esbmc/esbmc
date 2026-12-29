fn main() {
    let z = esbmc::any_f64();
    esbmc::assume(z > -2147483649.0 && z < 2147483648.0);
    let w = unsafe { z.to_int_unchecked::<i32>() };
    assert!(w == z as i32);
}
