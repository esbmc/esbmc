use std::mem::transmute;

#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[derive(Clone, Copy)]
union Words {
    words: [u32; 2],
}

fn main() {
    let p: [Padded; 2] = unsafe { transmute(Words { words: [1, 2] }) };
    assert!(p[0].a == 1);
}
