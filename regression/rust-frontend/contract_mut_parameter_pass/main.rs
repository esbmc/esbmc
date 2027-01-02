fn halve(mut x: u8) -> u8 {
    esbmc::ensures(|result: &u8| *result == x / 2);
    x /= 2;
    x
}

fn main() {
    halve(esbmc::any_u8());
}
