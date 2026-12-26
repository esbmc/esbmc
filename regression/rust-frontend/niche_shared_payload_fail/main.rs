#[derive(Clone, Copy, PartialEq)]
enum E {
    A(u32, char),
    B(u8, i16),
    C,
    D { flag: bool },
}

const K: E = E::B(9, -2);

fn pick(which: u8, x: u8) -> E {
    match which {
        0 => E::A(x as u32 + 1000, 'z'),
        1 => E::B(x, -(x as i16)),
        2 => E::C,
        _ => E::D { flag: x > 9 },
    }
}

fn build(make: impl Fn(u8, i16) -> E, x: u8) -> E {
    make(x, 5)
}

fn main() {
    let (which, x) = (esbmc::any_u8(), esbmc::any_u8());
    esbmc::assume(which < 4);
    let e = pick(which, x);
    let copy = unsafe { (&raw const e).read() };
    match e {
        E::A(n, c) => assert!(which == 0 && n == x as u32 + 1000 && c == 'z'),
        E::B(b, s) => assert!(which == 1 && b == x & 0x7f && s == -(x as i16)),
        E::C => assert!(which == 2),
        E::D { flag } => assert!(which == 3 && flag == (x > 9)),
    }
    assert!(copy == e);
    assert!(matches!(K, E::B(9, -2)));
    assert!(e != K);
    assert!(build(E::B, x) == E::B(x, 5));
}
