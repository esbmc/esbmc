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

const FILLED: Hollow = unsafe { std::mem::transmute::<u32, Hollow>(u32::MAX) };

fn main() {
    let copy = FILLED;
    let _v = unsafe { *(&raw const copy).cast::<[u8; 4]>() };
}
