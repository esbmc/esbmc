union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let b = Bits { byte: esbmc::any_u8() };
    let flag = unsafe { &*&raw const b.flag };
    assert!(*flag || !*flag);
}
