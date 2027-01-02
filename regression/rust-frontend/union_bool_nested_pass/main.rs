#[derive(Clone, Copy)]
union Inner {
    flag: bool,
    byte: u8,
}

union Outer {
    inner: Inner,
    byte: u8,
}

fn main() {
    let byte = esbmc::any_u8();
    let inner = unsafe { Outer { byte }.inner };
    assert!(unsafe { inner.byte } == byte);
    esbmc::assume(byte < 2);
    assert!(unsafe { Outer { byte }.inner.flag } == (byte == 1));
}
