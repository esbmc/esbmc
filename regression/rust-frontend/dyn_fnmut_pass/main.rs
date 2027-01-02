fn bump(f: &mut dyn FnMut(u32)) {
    f(2);
    f(3);
}

fn run(mut f: Box<dyn FnMut() -> u8>) -> u8 {
    f();
    f()
}

fn main() {
    let mut total = esbmc::any_u32();
    esbmc::assume(total < 100);
    let start = total;
    bump(&mut |d| total += d);
    assert!(total == start + 5);
    let mut n = esbmc::any_u8();
    esbmc::assume(n < 200);
    let first = n;
    assert!(run(Box::new(move || {
        n += 1;
        n
    })) == first + 2);
    let half = |v: u8| v / 2;
    let mut h = half;
    let m: &mut dyn FnMut(u8) -> u8 = &mut h;
    assert!(m(first) == first / 2);
}
