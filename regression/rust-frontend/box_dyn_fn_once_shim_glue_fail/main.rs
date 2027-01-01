// The call drops the closure it runs, and only that one.
use std::cell::Cell;
struct Guard<'a>(&'a Cell<u8>, u8);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + self.1);
    }
}
fn weight(guard: &Guard) -> u8 {
    guard.1
}
fn main() {
    let dropped = Cell::new(0);
    let (a, b) = (Guard(&dropped, 1), Guard(&dropped, 3));
    let first = move |x: u8| x + weight(&a);
    let second = move |x: u8| x + weight(&b);
    let use_first = esbmc::any_bool();
    let f: Box<dyn FnOnce(u8) -> u8 + '_> = if use_first {
        drop(second);
        dropped.set(0);
        Box::new(first)
    } else {
        drop(first);
        dropped.set(0);
        Box::new(second)
    };
    assert!(f(1) == if use_first { 2 } else { 4 });
    assert!(dropped.get() != 3);
}
