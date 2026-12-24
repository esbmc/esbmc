// The struct has 5 bytes, so byte 5 is past its end.
#[repr(C, packed)]
struct P {
    a: u32,
    b: u8,
}
fn main() {
    let p = P { a: 1, b: 2 };
    let bytes = (&raw const p).cast::<u8>();
    assert!(p.a == 1 && unsafe { *bytes.add(4) } == 2);
    let _past = unsafe { *bytes.add(5) };
}
