#[derive(Clone, Copy)]
enum E {
    Word(u32),
    Bytes([u8; 3]),
}
fn main() {
    let n = esbmc::any_u8();
    let mut e = if n == 0 { E::Word(7) } else { E::Bytes([n, 1, 2]) };
    if let E::Bytes(b) = &mut e {
        b[2] = 3;
    }
    if let E::Bytes(b) = e {
        assert!(b == [n, 1, 2]);
    }
}
