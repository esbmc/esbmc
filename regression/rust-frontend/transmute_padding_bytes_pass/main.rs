use std::mem::transmute;

#[repr(C)]
struct Padded {
    a: u8,
    b: u32,
    c: u16,
}

fn main() {
    let x = esbmc::any_u8();
    let bytes = [1, x, 0, 0, 2, x, 0, 3, 4, 5, x, 0];
    let p = unsafe { transmute::<[u8; 12], Padded>(bytes) };
    assert!(p.a == 1 && p.c == 0x0504);
    assert!(p.b == 0x0300_0002 | (x as u32) << 8);
}
