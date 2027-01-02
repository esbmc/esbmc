fn largest(values: &[u8]) -> u8 {
    esbmc::requires(|| values.len() == 2);
    esbmc::ensures(|r: &u8| values[0] <= *r && values[1] <= *r);
    if values[0] > values[1] { values[0] } else { values[1] }
}
fn main() {
    let values = [esbmc::any_u8(), esbmc::any_u8()];
    let m = largest(&values);
    assert!(values[0] <= m && values[1] < m);
}
// esbmc-oracle: abstracted: the contract admits what the body does not do.
