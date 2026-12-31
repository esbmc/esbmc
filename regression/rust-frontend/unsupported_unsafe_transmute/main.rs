fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let y: bool = unsafe { core::mem::transmute::<u8, bool>(x) };
    assert!(y || !y);
}
