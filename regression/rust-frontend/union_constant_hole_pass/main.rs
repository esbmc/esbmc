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
    esbmc::assume(i != 1);
    let h = PAIR;
    let byte = unsafe { *(&raw const h).cast::<u8>().add(i) };
    assert!(byte == [1, 0, 3, 2][i]);
}
