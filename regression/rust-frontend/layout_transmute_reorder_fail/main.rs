// True only if `b` stays in second place; rustc puts it first.
struct S {
    a: u8,
    b: u16,
    c: u8,
}
fn main() {
    let s = S { a: 1, b: 0x0302, c: 4 };
    let bytes: [u8; 4] = unsafe { core::mem::transmute(s) };
    assert!(bytes[1] == 2);
}
