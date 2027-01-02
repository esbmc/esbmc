fn f(x: u32) -> u32 {
    let limit = 100;
    esbmc::requires(|| x < limit);
    x
}
fn main() {
    f(1);
}
