#[derive(Copy, Clone, PartialEq)]
struct S {
    a: u8,
    b: u32,
}

#[derive(Copy, Clone, PartialEq)]
enum E {
    A(u32),
    B(u8, u16),
}

fn check<T: Copy + PartialEq>(v: T) {
    let a = Box::new(v);
    let b = a.clone();
    assert!(*a == v && *b == v);
}

fn main() {
    let x = esbmc::any_u32();
    check((1u8, x));
    check(S { a: 1, b: x });
    check(if x > 5 { E::A(x) } else { E::B(1, 2) });
    check([x > 5, true]);
    check('a');
    check(x as f64);
    check(&x);
    check(());
}
