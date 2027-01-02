fn double(x: u32) -> u32 {
    esbmc::requires(|| x < 10);
    esbmc::ensures(|r: &u32| *r == 2 * x);
    x + x
}

fn check(x: u32) {
    esbmc::requires(|| x < 20);
    assert!(x < 20);
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x <= 10);
    let f: fn(u32) -> u32 = double;
    let y = f(x);
    check(y);
    assert!(y == 2 * x);
}
