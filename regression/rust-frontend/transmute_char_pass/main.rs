use std::mem::transmute;

fn main() {
    let c = esbmc::any_char();
    let x = unsafe { transmute::<char, u32>(c) };
    assert!(x == c as u32);
    assert!(unsafe { transmute::<[u8; 4], char>(x.to_le_bytes()) } == c);
}
