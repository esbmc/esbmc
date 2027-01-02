fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
    esbmc::requires(|| x < 10);
    esbmc::ensures(|r: &u32| *r == x + 1);
    f(x)
}
fn add_one(x: u32) -> u32 {
    x + 1
}
fn main() {
    apply(add_one, esbmc::any_u32());
}
