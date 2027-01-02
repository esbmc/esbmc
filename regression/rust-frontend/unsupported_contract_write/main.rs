use std::cell::Cell;
fn f(calls: &Cell<u32>) -> u32 {
    esbmc::requires(|| calls.replace(1) == 0);
    calls.get()
}
fn main() {
    f(&Cell::new(0));
}
