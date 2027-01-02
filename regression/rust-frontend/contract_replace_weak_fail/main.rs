fn add_one(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    esbmc::ensures(|r: &u32| *r > x);
    x + 1
}
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 100);
    assert!(add_one(x) == x + 1);
}
// esbmc-oracle: abstracted: the contract admits what the body does not do.
