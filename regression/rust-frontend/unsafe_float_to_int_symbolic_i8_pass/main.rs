fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x > -129.0 && x < 128.0);
    let r = unsafe { x.to_int_unchecked::<i8>() };
    assert!(r == x as i8);
}
