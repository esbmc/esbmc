union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    esbmc::assume(byte < 2);
    let b = Bits { byte };
    let n = unsafe {
        match b {
            Bits { flag: true } => 1,
            Bits { flag: false } => 0,
        }
    };
    assert!(n == byte);
}
