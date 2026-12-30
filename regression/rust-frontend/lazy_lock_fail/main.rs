use std::cell::Cell;
use std::sync::LazyLock;

fn main() {
    let calls = Cell::new(0u8);
    let lazy = LazyLock::new(|| {
        calls.set(calls.get() + 1);
        calls.get()
    });
    let sum = *lazy + *lazy;
    assert!(sum == 3);
}
