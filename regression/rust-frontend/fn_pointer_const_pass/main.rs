fn inc(x: u8) -> u8 {
    x + 1
}

fn dbl(x: u8) -> u8 {
    x * 2
}

const F: fn(u8) -> u8 = inc;
const G: fn(u8, u8) -> u8 = u8::wrapping_add;
const T: [fn(u8) -> u8; 2] = [inc, dbl];

struct Ops {
    f: fn(u8) -> u8,
}

const OPS: Ops = Ops { f: dbl };

fn main() {
    assert!(F(1) == 2);
    assert!(G(255, 1) == 0);
    assert!(T[0](3) == 4);
    assert!(T[1](3) == 6);
    assert!((OPS.f)(5) == 10);
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    assert!(F(x) == x + 1);
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    assert!(T[i](1) == 2);
}
