// The bits written through the integer pointer are read back, a NaN's too.
fn main() {
    let bits = esbmc::any_u32();
    let mut x = 0.0f32;
    let p = (&raw mut x).cast::<u32>();
    unsafe {
        *p = bits;
        assert!(*p == bits);
    }
    assert!(x.is_nan() == (bits & 0x7fff_ffff > 0x7f80_0000));
}
