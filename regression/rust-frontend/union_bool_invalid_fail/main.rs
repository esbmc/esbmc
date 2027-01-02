union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte < 3);
    let b = Bits { byte };
    let flag = unsafe { b.flag };
    assert!(flag || !flag);
}
