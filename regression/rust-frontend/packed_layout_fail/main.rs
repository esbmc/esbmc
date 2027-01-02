// A write of all of `b` reaches the bytes 1 to 4, not 4 to 7.
#[repr(C, packed)]
struct P {
    a: u8,
    b: u32,
}
fn main() {
    let x = esbmc::any_u8();
    let p = P {
        a: 0,
        b: u32::from(x),
    };
    let bytes = (&raw const p).cast::<u8>();
    assert!(p.a == 0 && p.b == u32::from(x));
    assert!(unsafe { *bytes.add(1) } != 77);
}
