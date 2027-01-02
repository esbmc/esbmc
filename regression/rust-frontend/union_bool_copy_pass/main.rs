#[derive(Clone, Copy)]
union Bits {
    flag: bool,
    byte: u8,
}

fn same(b: Bits) -> Bits {
    b
}

fn main() {
    let byte = esbmc::any_u8();
    let b = Bits { byte };
    let c = same(b);
    assert!(unsafe { c.byte } == byte);
}
