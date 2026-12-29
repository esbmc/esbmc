fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 128);
    let y: i8 = unsafe { core::mem::transmute::<u8, i8>(x) };
    assert!(y > 0);
}
