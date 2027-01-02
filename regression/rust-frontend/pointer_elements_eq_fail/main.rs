fn main() {
    let (a, b) = (1u8, 1u8);
    let pointers = [&raw const a, &raw const b];
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(pointers[1..].contains(&pointers[i]));
}
