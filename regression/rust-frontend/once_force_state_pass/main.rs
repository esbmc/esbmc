use std::sync::Once;

fn main() {
    let once = Once::new();
    let mut poisoned = true;
    once.call_once_force(|state| poisoned = state.is_poisoned());
    assert!(!poisoned);
}
