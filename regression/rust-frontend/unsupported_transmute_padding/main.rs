struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let p: Padded = unsafe { core::mem::transmute::<[u8; 8], Padded>([0; 8]) };
    assert!(p.a == 0);
}
