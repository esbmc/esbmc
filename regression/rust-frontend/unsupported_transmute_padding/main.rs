struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let p = Padded { a: 1, b: 2 };
    let x = unsafe { core::mem::transmute::<Padded, [u8; 8]>(p) };
    assert!(x[0] != 9);
}
