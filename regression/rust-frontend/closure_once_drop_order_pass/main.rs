// The closure is dropped after its body and before the call returns, and its
// captures in the order of their first use.
use std::cell::Cell;
struct Guard<'a>(&'a Cell<u32>, u32);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}
fn log_of(guard: &Guard) -> u32 {
    guard.0.get()
}
fn run<F: FnOnce(u32, u8) -> u32>(f: F, x: u8) -> u32 {
    f(3, x)
}
fn main() {
    let x = esbmc::any_u8();
    let log = Cell::new(0);
    let (first, second) = (Guard(&log, 1), Guard(&log, 2));
    let g = move |a: u32, b: u8| log_of(&second) + log_of(&first) + a - b as u32 % 2;
    assert!(run(g, x) == 3 - x as u32 % 2);
    assert!(log.get() == 21);
}
