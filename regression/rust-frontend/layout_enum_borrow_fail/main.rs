enum E {
    A { p: u8, q: u64 },
    B([u32; 2]),
}
fn main() {
    let mut e = E::A { p: 1, q: u64::MAX - esbmc::any_bool() as u64 };
    if let E::A { q, .. } = &mut e {
        *q += 1;
    }
    let _ = matches!(e, E::A { p: 1, .. });
    e = E::B([1, 2]);
    let _ = e;
}
