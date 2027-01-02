fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u64| *r < 100);
    x
}
fn main() {
    f(1);
}
