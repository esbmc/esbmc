fn scaled(n: u32) -> u32 {
    esbmc::requires(|| n < 10);
    esbmc::ensures(|r: &u32| *r < 20);
    esbmc::ensures(|r: &u32| *r % 2 == 1);
    n * 2
}
fn main() {
    scaled(esbmc::any_u32());
}
