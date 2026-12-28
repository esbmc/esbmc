#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

// Byte 1 is padding in every field.
#[repr(C)]
#[derive(Clone, Copy)]
union Hollow {
    padded: Padded,
    first: u8,
}

fn filled() -> Hollow {
    let mut h = Hollow { first: 0 };
    unsafe { (&raw mut h).cast::<u8>().write_bytes(0xff, 4) };
    h
}

fn byte(h: *const Hollow, i: usize) -> u8 {
    unsafe { *h.cast::<u8>().add(i) }
}

fn read(h: Hollow) -> u8 {
    byte(&raw const h, 1)
}

fn main() {
    let x = read(filled());
    let _x = x;
}
