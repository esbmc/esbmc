// A closure that owns another one, and two closures that one macro makes.
fn run<F: FnOnce(u8) -> u8>(f: F) -> u8 {
    f(1)
}
macro_rules! xor_all {
    ($x:expr, $($n:expr),*) => {{
        let mut x = $x;
        $(
            let b = Box::new($n);
            let g = move |y: u8| y ^ *b;
            x ^= run(g);
        )*
        x
    }};
}
fn main() {
    let n = esbmc::any_u8();
    let b = Box::new(n);
    let inner = move |x| x ^ *b;
    let v = vec![n, 7];
    let outer = move |x| inner(x) ^ v[1];
    assert!(run(outer) == n ^ 6);
    assert!(xor_all!(n, 4u8, 8u8) == n ^ 12);
}
