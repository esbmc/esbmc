fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x > 0.0 && x < 10.0);
    // round breaks ties away from zero, round_ties_even to even: x = 0.5.
    assert!(x.round() == x.round_ties_even());
}
