fn ratio(n: u32, d: u32) -> u32 {
    esbmc::requires(|| d != 0 && n / d > 1);
    esbmc::ensures(|r: &u32| *r > 1 && *r <= n);
    n / d
}
fn scaled(n: u32, d: u32) -> u32 {
    esbmc::requires(|| d != 0);
    esbmc::requires(|| n / d < 10);
    esbmc::ensures(|r: &u32| *r < 20);
    esbmc::ensures(|r: &u32| *r % 2 == 0);
    n / d * 2
}
fn main() {
    let (n, d) = (esbmc::any_u32(), esbmc::any_u32());
    ratio(n, d);
    scaled(n, d);
}
