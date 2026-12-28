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

fn byte(h: *const Hollow, i: usize) -> u8 {
    unsafe { *h.cast::<u8>().add(i) }
}

fn main() {
    let mut h = Hollow { first: 0 };
    unsafe { (&raw mut h).cast::<u8>().write_bytes(0xff, 4) };
    let mut copy = Hollow { first: 0 };
    // An untyped copy keeps the padding.
    unsafe { std::ptr::copy_nonoverlapping(&raw const h, &raw mut copy, 1) };
    assert!(byte(&raw const copy, 1) == 0xff);
}
