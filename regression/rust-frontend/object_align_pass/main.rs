// Locals and statics are aligned for their type, however large they are.
static S: [u32; 8] = [3; 8];
struct P {
    a: u8,
    b: u64,
}
fn aligned<T>(p: *const T) -> bool {
    p as usize % core::mem::align_of::<T>() == 0
}
fn main() {
    let x: u8 = esbmc::any_u8();
    let words = [x as u32; 4];
    assert!(aligned(&raw const words) && aligned(&raw const words[1]));
    let p = P { a: x, b: 7 };
    assert!(aligned(&raw const p) && aligned(&raw const p.b));
    let wide = x as u128;
    assert!((&raw const wide) as usize % 16 == 0);
    assert!(aligned(&raw const S));
    let first = unsafe { *(&raw const words as *const u32) };
    assert!(first == p.a as u32 && wide == first as u128 && p.b == 7 && S[7] == 3);
}
