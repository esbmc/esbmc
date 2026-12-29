fn adder<T: Copy>(base: T, pick: bool, other: T) -> T {
    let choose = |v: T| if pick { v } else { base };
    choose(other)
}

fn wrap<T: Copy>(v: T) -> T {
    let c = move || v;
    match Some(c) {
        Some(f) => f(),
        None => v,
    }
}

fn twice<F: Fn(u16) -> u16>(f: F, x: u16) -> u16 {
    f(f(x))
}

fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_u64();
    let p = esbmc::any_bool();
    assert!(adder(a, p, -1) == if p { -1 } else { a });
    assert!(adder(b, p, 9) == if p { 9 } else { b });
    assert!(wrap(a) == a && wrap(b) == b);
    let x = esbmc::any_u16();
    esbmc::assume(x < 1000);
    assert!(twice(|v| v + 3, x) == x + 6);
    let step = 2;
    assert!(twice(move |v| v * step, x) == 4 * x);
}
