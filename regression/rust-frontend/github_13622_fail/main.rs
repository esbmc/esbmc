enum K<'a> {
    A(&'a u8, char),
    B(u8),
    C,
}
fn main() {
    let x = 7u8;
    let mut k = K::A(&x, 'a');
    if let K::A(_, c) = &mut k {
        unsafe { *(c as *mut char as *mut u32) = 0x11_0001 };
    }
    assert!(!matches!(k, K::C));
    let _ = (K::B(1), K::C);
}
