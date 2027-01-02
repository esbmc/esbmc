// The write activates B, whose data are then the first bytes of A's payload.
// The frontend gives B a place of its own, so it reports the read.
enum K<'a> {
    A(&'a u8, char),
    B(u8),
    C,
}

fn main() {
    let x = 7u8;
    let mut k = K::A(&x, 'a');
    if let K::A(_, c) = &mut k {
        unsafe { *(c as *mut char as *mut u32) = 0x11_0000 };
    }
    assert!(!matches!(k, K::B(_)));
    let _ = K::C;
}
