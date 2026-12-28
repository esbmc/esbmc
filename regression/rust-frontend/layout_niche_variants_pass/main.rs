#[derive(Clone, Copy)]
enum E {
    Low,
    Data(char, u8),
    High,
}
fn code(e: &E) -> u32 {
    match e {
        E::Low => 1,
        E::Data(c, b) => 100 + *c as u32 + *b as u32,
        E::High => 3,
    }
}
fn main() {
    let k = esbmc::any_u8();
    let c = esbmc::any_char();
    let e = match k {
        0 => E::Low,
        1 => E::High,
        _ => E::Data(c, k),
    };
    let expected = match k {
        0 => 1,
        1 => 3,
        _ => 100 + c as u32 + k as u32,
    };
    assert!(size_of::<E>() == 8);
    assert!(code(&e) == expected);
}
