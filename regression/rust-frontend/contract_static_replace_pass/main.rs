static LIMITS: [u32; 2] = [10, 20];
fn scale(x: u32) -> u32 {
    esbmc::requires(|| x <= LIMITS[1]);
    esbmc::ensures(|r: &u32| *r == 3 * x);
    x * (LIMITS[1] - LIMITS[0] - 7)
}
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x <= 20);
    assert!(scale(x) <= LIMITS[1] * 3);
}
