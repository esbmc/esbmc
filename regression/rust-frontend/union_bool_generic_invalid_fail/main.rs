#[derive(Clone, Copy)]
union Bits<T: Copy> {
    value: T,
    byte: u8,
}

fn value<T: Copy>(b: Bits<T>) -> T {
    unsafe { b.value }
}

fn main() {
    let byte = esbmc::any_u8();
    assert!(value(Bits::<u8> { byte }) == byte);
    let flag = value(Bits::<bool> { byte });
    assert!(flag || !flag);
}
