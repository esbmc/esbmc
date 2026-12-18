fn main() {
    let y = esbmc::any_f32();
    esbmc::assume(y > -1.0 && y < 16777216.0);
    let q = unsafe { y.to_int_unchecked::<u128>() };
    assert!(q == y as u128);
}
