use std::mem::transmute;

#[repr(u8)]
enum Packet {
    Empty,
    Byte(u8),
}

fn main() {
    let p = unsafe { transmute::<[u8; 2], Packet>([1, esbmc::any_u8()]) };
    assert!(matches!(p, Packet::Byte(_)));
}
