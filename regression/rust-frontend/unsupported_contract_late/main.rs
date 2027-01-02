fn f(mut x: u32) -> u32 {
    x /= 2;
    esbmc::requires(|| x < 100);
    x
}
fn main() {
    f(1);
}
