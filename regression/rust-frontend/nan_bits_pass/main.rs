// Only a NaN's sign and payload are open.
fn bits(x: &f32) -> u32 {
    unsafe { *(x as *const f32).cast::<u32>() }
}

fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    if x.is_nan() {
        assert!(bits(&x) & 0x7fff_ffff > 0x7f80_0000);
    } else {
        assert!(f32::from_bits(bits(&x)) == x);
        assert!(bits(&x) & 0x7fff_ffff <= 0x7f80_0000);
        assert!(bits(&x) >> 31 == x.is_sign_negative() as u32);
        if bits(&x) == bits(&y) {
            assert!(x == y);
        }
    }
}
