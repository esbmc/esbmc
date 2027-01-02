// esbmc-oracle: abstracted: the contract admits results that the body does not give.
fn half(x: u32) -> u32 {
    esbmc::ensures(|result: &u32| *result <= x);
    x / 2
}

fn main() {
    let x = esbmc::any_u32();
    let y = half(x);
    assert!(y <= x);
    assert!(y == x / 2);
}
