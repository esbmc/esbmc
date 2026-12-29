fn main() {
    let x = esbmc::any_u16();
    let b: [u8; 2] = unsafe { core::mem::transmute::<u16, [u8; 2]>(x) };
    assert!(b[0] == b[1]);
}
