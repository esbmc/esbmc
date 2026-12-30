use std::cell::Cell;
use std::sync::Once;

fn main() {
    let calls = Cell::new(0u8);
    let once = Once::new();
    let x = esbmc::any_u8();
    once.call_once(|| calls.set(x));
    once.call_once(|| calls.set(0));
    assert!(calls.get() != 77);
}
