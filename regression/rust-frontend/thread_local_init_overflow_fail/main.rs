use std::cell::Cell;
thread_local! { static N: Cell<u8> = Cell::new(esbmc::any_u8() + 1); }
fn main() {
    if esbmc::any_bool() {
        N.with(|n| n.set(0));
    }
}
