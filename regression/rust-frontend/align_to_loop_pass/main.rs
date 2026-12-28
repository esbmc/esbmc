#[repr(align(8))]
struct Aligned([u8; 32]);

fn main() {
    let v = esbmc::any_u8();
    let a = Aligned([v; 32]);
    let (head, body, tail) = unsafe { a.0[3..].align_to::<u64>() };
    let mut n = 0;
    for &b in head {
        assert!(b == v);
        n += 1;
    }
    for &w in body {
        assert!(w as u8 == v && (w >> 56) as u8 == v);
        n += 8;
    }
    assert!(n == 29 && tail.is_empty());
}
