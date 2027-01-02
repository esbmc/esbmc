fn check(x: u32) {
    esbmc::ensures(|_: &()| x < 10);
    assert!(x < 10);
}
fn main() {
    let x = esbmc::any_u32();
    check(x);
    assert!(x < 10);
}
// esbmc-oracle: abstracted: the body does not satisfy the contract.
