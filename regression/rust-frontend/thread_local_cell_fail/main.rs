use std::cell::Cell;
thread_local! {
    static COUNT: Cell<u8> = Cell::new(3);
}
fn bump(n: u8) {
    COUNT.with(|c| c.set(c.get().wrapping_add(n)));
}
fn main() {
    let n = esbmc::any_u8();
    bump(n);
    bump(1);
    assert!(COUNT.get() == n.wrapping_add(3));
}
