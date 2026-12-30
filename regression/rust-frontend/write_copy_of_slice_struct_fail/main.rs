use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u32();
    let mut buf = [const { MaybeUninit::<Padded>::uninit() }; 2];
    let s = buf.write_copy_of_slice(&[Padded { a: 1, b: 2 }, Padded { a: 3, b: x }]);
    assert!(s[0].a == 1 && s[0].b == 2 && s[1].a == 3);
    assert!(s[1].b != 77);
}
