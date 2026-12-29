struct S {
    a: u8,
    b: u16,
    c: u8,
}
fn main() {
    let (a, b, c) = (esbmc::any_u8(), esbmc::any_u16(), esbmc::any_u8());
    let bytes: [u8; 4] = unsafe { core::mem::transmute(S { a, b, c }) };
    let at = core::mem::offset_of!(S, b);
    assert!(u16::from_ne_bytes([bytes[at], bytes[at + 1]]) == b);
    assert!(bytes[core::mem::offset_of!(S, a)] == a);
    let s: S = unsafe { core::mem::transmute(bytes) };
    assert!(s.a == a && s.b == b && s.c == c);
}
