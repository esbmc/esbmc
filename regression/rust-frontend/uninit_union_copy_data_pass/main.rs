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

fn main() {
    let h = filled();
    let copy = h;
    assert!(byte(&raw const copy, 0) == 0xff);
    assert!(byte(&raw const copy, 2) == 0xff);
    assert!(byte(&raw const copy, 3) == 0xff);
    assert!(unsafe { copy.padded.b } == 0xffff);
}
