const DIGITS: &[u8] = &[4, 5, 6];

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(DIGITS[i] != 6);
}
