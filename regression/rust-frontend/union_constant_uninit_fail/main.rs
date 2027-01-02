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

const FIRST: Hollow = Hollow { first: 9 };

fn main() {
    let _b = unsafe { FIRST.padded.b };
}
