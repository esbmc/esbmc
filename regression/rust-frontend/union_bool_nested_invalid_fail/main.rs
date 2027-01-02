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
    let outer = Outer { byte: esbmc::any_u8() };
    let flag = unsafe { outer.inner.flag };
    assert!(flag || !flag);
}
