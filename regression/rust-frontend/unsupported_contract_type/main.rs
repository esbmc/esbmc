fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u64| *r == 1);
    x
}
fn main() {
    f(1);
}
