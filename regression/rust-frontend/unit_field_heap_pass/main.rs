fn main() {
    let x = esbmc::any_u16();
    let b = Box::new((x, ()));
    let p = &raw const *b as *const u8;
    let (low, high) = unsafe { (*p, *p.add(1)) };
    assert!(u16::from_le_bytes([low, high]) == x);
}
