fn f(x: u32) -> u32 {
    esbmc::requires(|| esbmc::any_bool());
    x
}
fn main() {
    f(1);
}
