// Payloads of different shapes in one place: bool, float, array, struct, enum.
#[derive(Clone, Copy, PartialEq)]
struct P {
    x: u8,
    y: u64,
}
#[derive(Clone, Copy, PartialEq)]
enum E {
    Flag(bool),
    Float(f32),
    Bytes([u8; 3]),
    Point { p: P, z: char },
    Inner(Option<u16>),
    Empty,
}
fn pick(k: u8, n: u8) -> E {
    match k {
        0 => E::Flag(n > 3),
        1 => E::Float(n as f32),
        2 => E::Bytes([n, 1, 2]),
        3 => E::Point { p: P { x: n, y: 9 }, z: 'z' },
        4 => E::Inner(Some(n as u16)),
        _ => E::Empty,
    }
}
fn main() {
    let (k, n) = (esbmc::any_u8(), esbmc::any_u8());
    let mut e = pick(k, n);
    match &mut e {
        E::Flag(b) => assert!(*b == (n > 3)),
        E::Float(f) => assert!(*f == n as f32),
        E::Bytes(b) => {
            b[2] = n;
            assert!(b[0] == b[2] && b[1] == 1);
        }
        E::Point { p, z } => assert!(p.x == n && p.y == 9 && *z == 'z'),
        E::Inner(i) => assert!(*i == Some(n as u16)),
        E::Empty => assert!(k > 4),
    }
    if let E::Bytes(b) = e {
        assert!(b == [n, 1, n]);
    }
}
