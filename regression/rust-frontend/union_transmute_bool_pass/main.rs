use std::mem::transmute;

#[derive(Clone, Copy)]
union Flag {
    byte: u8,
    flag: bool,
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte < 2);
    let flag: bool = unsafe { transmute(Flag { byte }) };
    assert!(flag == (byte == 1));
}
