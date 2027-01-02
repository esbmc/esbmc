fn halve(mut n: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r == n / 2);
    n /= 2;
    n
}
fn main() {
    halve(esbmc::any_u32());
}
