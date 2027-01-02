fn add_one(x: u8) -> u8 {
    esbmc::requires(|| x > 250);
    esbmc::ensures(|result: &u8| *result == 0);
    x + 1
}

fn main() {
    assert!(add_one(3) == 4);
}
