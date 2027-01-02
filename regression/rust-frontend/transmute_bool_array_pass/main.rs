use std::mem::transmute;

fn main() {
    let x = [esbmc::any_u8(), esbmc::any_u8(), 0, 1];
    esbmc::assume(x[0] < 2 && x[1] < 2);
    let y = unsafe { transmute::<[u8; 4], [bool; 4]>(x) };
    assert!(y[0] == (x[0] == 1) && y[1] == (x[1] == 1) && !y[2] && y[3]);
    let z = unsafe { transmute::<[bool; 4], u32>(y) };
    assert!(z == u32::from_le_bytes(x));
}
