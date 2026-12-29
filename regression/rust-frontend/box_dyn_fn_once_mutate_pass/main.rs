fn main() {
    let n = esbmc::any_u8();
    let d = 7;
    esbmc::assume(n < 100);
    let mut m = n;
    let c = move |d| {
        m += d;
        m
    };
    let f: Box<dyn FnOnce(u8) -> u8> = Box::new(c);
    let r = f(d);
    assert!(r == n + d);
    assert!(m == n);
}
