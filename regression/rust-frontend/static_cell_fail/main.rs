use std::cell::Cell;
struct S(Cell<u8>);
unsafe impl Sync for S {}
static V: S = S(Cell::new(1));
fn main() {
    V.0.set(V.0.get() + 1);
    assert!(V.0.get() == 1);
}
