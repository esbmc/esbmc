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

struct Holder {
    id: u32,
    hollow: Hollow,
}

fn main() {
    let mut h = Hollow { first: 0 };
    unsafe { (&raw mut h).cast::<u8>().write_bytes(0xff, 4) };
    let s = Holder { id: 1, hollow: h };
    assert!(s.id == 1);
    let x = byte(&raw const s.hollow, 1);
    let _x = x;
}
