// The guard is dropped when the call returns.
use std::cell::Cell;
struct Guard<'a>(&'a Cell<u32>);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
fn run<F: FnOnce() -> u32>(f: F) -> u32 {
    f()
}
fn main() {
    let dropped = Cell::new(0);
    let guard = Guard(&dropped);
    let g = move || {
        let guard = &guard;
        guard.0.get()
    };
    assert!(run(g) == 0);
    assert!(dropped.get() == 0);
}
