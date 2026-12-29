fn main() {
    // 255.9 fits a u8; 256.0 does not.
    let x = esbmc::any_f32();
    esbmc::assume(x >= 256.0 && x < 300.0);
    let r = unsafe { x.to_int_unchecked::<u8>() };
    let _ = r;
}
