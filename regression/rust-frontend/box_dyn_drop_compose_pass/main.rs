// A closure that owns a `Box<dyn Fn>` is itself boxed as the same `dyn Fn`:
// its drop glue goes through the dispatcher that called it.
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 100);
    let f: Box<dyn Fn(u8) -> u8> = Box::new(move |x| x + n);
    let g: Box<dyn Fn(u8) -> u8> = Box::new(move |x| f(x) + 1);
    assert!(g(1) == n + 2);
}
