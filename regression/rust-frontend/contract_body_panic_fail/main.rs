fn inverse(x: u8) -> u8 {
    esbmc::requires(|| x < 10);
    esbmc::ensures(|r: &u8| *r <= 100);
    100 / x
}

fn main() {
    inverse(esbmc::any_u8());
}
