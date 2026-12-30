use std::cell::Cell;
use std::sync::Once;

fn main() {
    let calls = Cell::new(0u8);
    let once = Once::new();
    assert!(!once.is_completed());
    for _ in 0..3 {
        once.call_once(|| calls.set(calls.get() + 1));
        assert!(once.is_completed());
    }
    once.call_once_force(|_| calls.set(9));
    once.wait();
    assert!(calls.get() == 1);
}
