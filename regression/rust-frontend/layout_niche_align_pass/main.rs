// A niche tag in an over-aligned payload: the enum takes 32 bytes, 32-aligned.
#[repr(align(32))]
#[derive(Clone, Copy)]
struct A(char, u8);

fn main() {
    let n = esbmc::any_u8();
    let e = if n == 0 { None } else { Some(A(char::from(n), n)) };
    let v = [e, None, e];
    assert!(&raw const v[1] as usize % 32 == 0);
    assert!(&raw const v[1] as usize - &raw const v[0] as usize == 32);
    assert!(v[1].is_none());
    if let Some(a) = v[2] {
        assert!(a.0 == char::from(n) && a.1 != 0);
    }
}
