fn next(x: u8) -> u8 {
    esbmc::requires(|| x + 1 > 0);
    esbmc::ensures(|result: &u8| *result == x + 1);
    x.wrapping_add(1)
}

fn main() {
    next(esbmc::any_u8());
}
