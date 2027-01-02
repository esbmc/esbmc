union Bits {
    flag: bool,
    byte: u8,
}

fn main() {
    let on = esbmc::any_bool();
    let mut b = Bits { byte: esbmc::any_u8() };
    b.flag = on;
    let _ = &b;
    assert!(size_of::<Bits>() == 1);
}
