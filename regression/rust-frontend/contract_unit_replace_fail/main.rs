fn check(x: u32) {
    esbmc::ensures(|_: &()| x < 20);
    assert!(x < 10);
}
fn main() {
    let x = esbmc::any_u32();
    check(x);
    assert!(x < 10);
}
// esbmc-oracle: abstracted: the contract admits what the body does not do.
