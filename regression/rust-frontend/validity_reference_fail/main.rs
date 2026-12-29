fn flag(byte: &u8) -> &bool {
    unsafe { &*(byte as *const u8 as *const bool) }
}

fn main() {
    let x = esbmc::any_u8();
    let b = *flag(&x);
    assert!(b || !b);
}
