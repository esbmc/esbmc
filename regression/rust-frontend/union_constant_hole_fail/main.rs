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

const PAIR: Hollow = Hollow { padded: Padded { a: 1, b: 515 } };

fn main() {
    let i = esbmc::any_u8() as usize % 4;
    let h = PAIR;
    let _byte = unsafe { *(&raw const h).cast::<u8>().add(i) };
}
