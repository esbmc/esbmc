use std::cell::Cell;
use std::sync::Once;

fn main() {
    let calls = Cell::new(0u8);
    let once = Once::new();
    if esbmc::any_bool() {
        once.call_once(|| calls.set(1));
    }
    once.call_once(|| calls.set(calls.get() + 2));
    assert!(calls.get() == 1 || calls.get() == 2);
    assert!(once.is_completed());
}
