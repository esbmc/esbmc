union Bits {
    float: f32,
    wide: u32,
}

fn main() {
    let x = f32::NAN;
    let b = &raw const x as *const Bits;
    assert!(unsafe { (*b).wide } != 0);
}
