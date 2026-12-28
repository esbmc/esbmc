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

#[repr(C)]
#[derive(Clone, Copy)]
union Outer {
    hollow: Hollow,
    half: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Alone {
    hollow: Hollow,
}

fn main() {
    let mut o = Outer { half: 0 };
    let mut a = Alone { hollow: Hollow { first: 0 } };
    unsafe {
        (&raw mut o).cast::<u8>().write_bytes(0xff, 4);
        (&raw mut a).cast::<u8>().write_bytes(0xff, 4);
    }
    // Byte 1 is data in `half`.
    let kept = o;
    assert!(byte((&raw const kept).cast(), 1) == 0xff);
    let copy = a;
    let x = byte((&raw const copy).cast(), 1);
    let _x = x;
}
