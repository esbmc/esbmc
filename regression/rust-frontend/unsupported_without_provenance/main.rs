fn main() {
    let x = 7u8;
    let address = (&raw const x).addr();
    // A pointer without provenance may not read `x`, whatever its address.
    let p = std::ptr::without_provenance::<()>(address).cast::<u8>();
    assert!(unsafe { *p } == 7);
}
