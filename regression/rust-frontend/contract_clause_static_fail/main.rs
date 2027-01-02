static LIMITS: [u32; 2] = [10, 20];
fn index(x: u32) -> u32 {
    esbmc::requires(|| x <= LIMITS[1]);
    esbmc::ensures(|r: &u32| *r < LIMITS[0]);
    x / 2
}
fn main() {
    index(esbmc::any_u32());
}
