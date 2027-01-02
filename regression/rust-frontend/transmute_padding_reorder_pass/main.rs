use std::mem::transmute;

// rustc may order the fields by alignment.
struct Mixed {
    a: u8,
    b: u32,
    c: u8,
}

fn main() {
    let (a, c) = (esbmc::any_u8(), esbmc::any_u8());
    let m = unsafe {
        transmute::<Mixed, Other>(Mixed {
            a,
            b: 0x0102_0304,
            c,
        })
    };
    assert!(m.a == a && m.b == 0x0102_0304 && m.c == c);
}

struct Other {
    a: u8,
    b: u32,
    c: u8,
}
