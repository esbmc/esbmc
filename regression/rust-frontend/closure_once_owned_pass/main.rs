// `g` only borrows `b` when it runs, so it is an `Fn` closure. Called as an
// `FnOnce`, it is dropped after its body, which frees the box once.
fn run<F: FnOnce(u8) -> u8>(f: F) -> u8 {
    f(1)
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 255);
    let b = Box::new(n);
    let g = move |x| *b + x;
    assert!(run(g) == n + 1);
}
