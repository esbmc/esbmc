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
    let mut h = Hollow { first: esbmc::any_u8() };
    unsafe { (&raw mut h).cast::<u8>().write_bytes(0xff, 4) };
    // The copy of `h` has no padding.
    let _w: u32 = unsafe { transmute(h) };
}
