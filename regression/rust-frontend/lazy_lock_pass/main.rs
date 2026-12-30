use std::cell::Cell;
use std::sync::LazyLock;

fn main() {
    let x = esbmc::any_u8();
    let calls = Cell::new(0u8);
    let lazy = LazyLock::new(|| {
        calls.set(calls.get() + 1);
        x ^ 1
    });
    assert!(calls.get() == 0);
    assert!(*lazy == x ^ 1);
    assert!(*lazy == x ^ 1);
    assert!(calls.get() == 1);
}
