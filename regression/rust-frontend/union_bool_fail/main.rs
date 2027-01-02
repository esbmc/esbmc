union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let b = Bits { flag: esbmc::any_bool() };
    unsafe {
        assert!(b.byte < 2);
        assert!(b.byte == 0);
    }
}
