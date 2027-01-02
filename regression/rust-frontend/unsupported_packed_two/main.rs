// `p.byte_add(1).read()` is misaligned, which `packed` in IREP2 cannot say.
#[repr(C, packed(2))]
#[derive(Clone, Copy)]
struct P {
    a: u32,
    b: u8,
}
fn main() {
    let a = [P { a: 0, b: 0 }; 3];
    let q = unsafe { a.as_ptr().wrapping_byte_add(1).read() };
    assert!(q.b == 0);
}
