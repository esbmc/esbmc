fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
    esbmc::requires(|| x < 10);
    esbmc::ensures(|r: &u32| *r == x + 1);
    f(x)
}
fn add_two(x: u32) -> u32 {
    x + 2
}
fn main() {
    apply(add_two, esbmc::any_u32());
}
