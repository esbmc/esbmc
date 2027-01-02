use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[derive(Clone, Copy)]
union View {
    halves: [u16; 2],
    padded: Padded,
}

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let v: View = unsafe { transmute(Word { bytes: [x, 7, y, 1] }) };
    unsafe {
        assert!(v.halves == [x as u16 + 7 * 256, y as u16 + 256]);
        assert!(v.padded.a == x && v.padded.b == y as u16 + 256);
    }
}
