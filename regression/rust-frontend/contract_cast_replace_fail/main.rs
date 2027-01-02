// esbmc-oracle: abstracted: the contract admits results that the body does not give.
fn clear_low(x: u32) -> u32 {
    esbmc::ensures(|result: &u32| *result as u8 == 0);
    x & 0
}

fn main() {
    let y = clear_low(esbmc::any_u32());
    assert!(y as u8 == 0);
    assert!(y == 0);
}
