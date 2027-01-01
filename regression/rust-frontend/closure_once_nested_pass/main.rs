// A closure that owns another one, and two closures at one place in the source: one
// repetition of a macro makes each.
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
    let b = Box::new(n);
    let inner = move |x| x ^ *b;
    let v = vec![n, 7];
    let outer = move |x| inner(x) ^ v[1];
    assert!(run(outer) == n ^ 6);
    assert!(xor_all!(n, &log, 4, 8) == n ^ 12);
    assert!(log.get() == 12);
}
