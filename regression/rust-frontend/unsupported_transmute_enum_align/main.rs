use std::mem::transmute;

#[repr(u8, align(2))]
enum Wide {
    A,
    B,
}

fn main() {
    // The second byte of a `Wide` is padding.
    let bits = unsafe { transmute::<Wide, u16>(Wide::B) };
    assert!(bits & 1 == 1);
}
