fn inc(x: u8) -> u8 {
    x + 1
}

fn twice(x: u8) -> u8 {
    x.wrapping_mul(2)
}

fn apply<F: Fn(u8) -> u8>(f: F, x: u8) -> u8 {
    f(x)
}

fn apply_mut<F: FnMut(u8) -> u8>(mut f: F, x: u8) -> u8 {
    f(x)
}

fn apply_once<F: FnOnce(u8) -> u8>(f: F, x: u8) -> u8 {
    f(x)
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    assert!(apply(inc, x) == x + 1);
    assert!(apply_mut(twice, x) == 2 * x);
    let p: fn(u8) -> u8 = if esbmc::any_bool() { inc } else { twice };
    assert!(apply(p, x) > x || x == 0);
    assert!(apply_mut(p, x) == p(x));
    let r = &p;
    assert!(apply_once(r, x) == inc(x) || apply_once(p, x) == twice(x));
}
