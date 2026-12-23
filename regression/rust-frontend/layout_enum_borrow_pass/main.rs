// Writes through references into overlapping payloads, and of a whole variant.
enum E {
    A { p: u8, q: u64 },
    B([u32; 2]),
}
fn bump(x: &mut u64) {
    *x += 1;
}
fn main() {
    let q = esbmc::any_u32() as u64;
    let mut e = E::A { p: 1, q };
    if let E::A { q, .. } = &mut e {
        bump(q);
    }
    match e {
        E::A { p, q: r } => assert!(p == 1 && r == q + 1),
        _ => unreachable!(),
    }
    let p = &raw mut e;
    unsafe { p.write(E::B([1, 2])) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    if let E::B(a) = &mut e {
        a[i] = 7;
    }
    assert!(matches!(e, E::B(a) if a[i] == 7 && a[1 - i] == 2 - i as u32));
}
