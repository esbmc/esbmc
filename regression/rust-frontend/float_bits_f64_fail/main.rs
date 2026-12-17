fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x.is_normal());
    // The exponent field of a normal double is neither 0 nor 0x7FF.
    assert!((x.to_bits() >> 52) & 0x7FF != 1);
}
