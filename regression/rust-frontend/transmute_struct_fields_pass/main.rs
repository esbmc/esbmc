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
    let len = esbmc::any_u16();
    let [a, b] = len.to_le_bytes();
    let h = unsafe { transmute::<[u8; 4], Header>([a, b, 1, 9]) };
    assert!(h.len == len && h.last && h.kind == Kind::B);
    assert!(unsafe { transmute::<Header, u32>(h) } == 0x0901_0000 | len as u32);
}
