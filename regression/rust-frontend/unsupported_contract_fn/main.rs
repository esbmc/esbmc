fn yes() -> bool {
    true
}
fn f(x: u32) -> u32 {
    esbmc::requires(yes);
    x
}
fn main() {
    f(1);
}
