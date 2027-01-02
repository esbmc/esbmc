use std::mem::transmute;

#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

// Byte 1 is padding in every field.
#[derive(Clone, Copy)]
union Hollow {
    padded: Padded,
    first: u8,
}

fn main() {
    let (a, b) = (esbmc::any_u8(), esbmc::any_u8());
    let h = Hollow { padded: Padded { a, b: b as u16 + 256 } };
    let p: Padded = unsafe { transmute(h) };
    assert!(p.a == a && p.b == b as u16 + 256);
    let h: Hollow = unsafe { transmute(p) };
    assert!(unsafe { h.padded.b } == b as u16 + 256);
}
