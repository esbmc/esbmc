// Each of the two closures drops its own guard, 4 and 8.
use std::cell::Cell;
struct Guard<'a, const N: u8>(&'a Cell<u8>);
impl<const N: u8> Drop for Guard<'_, N> {
    fn drop(&mut self) {
        self.0.set(self.0.get() ^ N);
    }
}
fn run<F: FnOnce(u8) -> u8>(f: F) -> u8 {
    f(1)
}
macro_rules! xor_all {
    ($x:expr, $log:expr, $($n:expr),*) => {{
        let mut x = $x;
        $(
            let guard = Guard::<$n>($log);
            let g = move |y: u8| {
                let _guard = &guard;
                y ^ $n
            };
            x ^= run(g);
        )*
        x
    }};
}
fn main() {
    let n = esbmc::any_u8();
    let log = Cell::new(0);
    assert!(xor_all!(n, &log, 4, 8) == n ^ 12);
    assert!(log.get() != 12);
}
