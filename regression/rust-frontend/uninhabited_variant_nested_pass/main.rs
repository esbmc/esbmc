use std::convert::Infallible;

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
enum E {
    A(char),
    B(Infallible),
    C,
    D,
}

fn pick(n: u8) -> Option<E> {
    match n {
        0 => None,
        1 => Some(E::A('x')),
        2 => Some(E::C),
        _ => Some(E::D),
    }
}

fn main() {
    let n = esbmc::any_u8();
    let e = pick(n);
    let index = match e {
        None => 0,
        Some(E::A(c)) => {
            assert!(c == 'x');
            1
        }
        Some(E::B(i)) => match i {},
        Some(E::C) => 2,
        Some(E::D) => 3,
    };
    assert!(index == n.min(3));
    assert!(e == pick(n));
}
