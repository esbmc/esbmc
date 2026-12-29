fn main() {
    let z = esbmc::any_f64();
    esbmc::assume(z > -1.0e30 && z < 1.0e30);
    let r = unsafe { z.to_int_unchecked::<i128>() };
    assert!(r == z as i128);
}
