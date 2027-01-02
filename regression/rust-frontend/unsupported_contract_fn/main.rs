fn holds() -> bool {
    true
}
fn f(x: u32) -> u32 {
    esbmc::requires(holds);
    x
}
fn main() {
    f(1);
}
