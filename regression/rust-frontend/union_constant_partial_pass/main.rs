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
    let x = esbmc::any_u8();
    let mut h = FIRST;
    assert!(unsafe { h.first } == 9);
    h.padded.b = x as u16;
    assert!(unsafe { h.padded.a == 9 && h.padded.b == x as u16 });
}
