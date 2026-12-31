// esbmc-oracle: enclosure draws
fn main() {
    let zero = esbmc::any_f32();
    esbmc::assume(zero == 0.0);
    // x86 makes the second NaN negative.
    let nans = [f32::NAN, zero / zero];
    let mut bytes = [0u8; 8];
    unsafe {
        std::ptr::copy_nonoverlapping(nans.as_ptr().cast::<u8>(), bytes.as_mut_ptr(), 8);
    }
    assert!(bytes[3] == bytes[7]);
}
