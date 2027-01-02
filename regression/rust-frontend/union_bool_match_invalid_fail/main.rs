union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let b = Bits { byte: esbmc::any_u8() };
    let n = unsafe {
        match b {
            Bits { flag: true } => 1,
            Bits { flag: false } => 0,
        }
    };
    assert!(n < 2);
}
