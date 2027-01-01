use std::mem::transmute;

#[repr(u8)]
#[derive(PartialEq)]
enum Kind {
    A = 7,
    B = 9,
}

#[repr(C)]
struct Header {
    len: u16,
    last: bool,
    kind: Kind,
}

fn main() {
    let kind = esbmc::any_u8();
    esbmc::assume(kind == 7 || kind == 8);
    let h = unsafe { transmute::<[u8; 4], Header>([0, 0, 1, kind]) };
    assert!(h.last && h.len == 0);
}
