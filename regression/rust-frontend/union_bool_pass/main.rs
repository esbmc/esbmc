union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    let mut b = Bits { byte: byte & 1 };
    assert!(unsafe { b.flag } == (byte % 2 == 1));
    b.flag = byte > 9;
    assert!(unsafe { b.byte } == u8::from(byte > 9));
}
