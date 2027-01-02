fn clear(values: &mut [u8; 3], i: usize) {
    esbmc::requires(|| i < values.len());
    esbmc::ensures(|_: &()| values[i] == 0);
    values[i] = 0;
}
fn main() {
    let mut values = [1, 2, 3];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    clear(&mut values, i);
    assert!(values[i] == 0);
}
