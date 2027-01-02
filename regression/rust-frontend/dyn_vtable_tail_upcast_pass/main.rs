trait Super {
    fn base(&self) -> u32;
}
trait Sub: Super {}
impl Super for u8 {
    fn base(&self) -> u32 {
        *self as u32
    }
}
impl Super for u32 {
    fn base(&self) -> u32 {
        *self
    }
}
impl Sub for u8 {}
impl Sub for u32 {}
// The alignment of the tail fixes its offset: 1 for a u8, 4 for a u32.
#[repr(C)]
struct Tail<T: ?Sized>(u8, T);

fn main() {
    let first: &dyn Super = &1u32;
    assert!(first.base() == 1);
    let (byte, word) = (Tail(1, 7u8), Tail(2, 70000u32));
    let second = esbmc::any_bool();
    let sub: &Tail<dyn Sub> = if second { &word } else { &byte };
    let up: &Tail<dyn Super> = sub;
    assert!(up.1.base() == if up.0 == 2 { 70000 } else { 7 });
}
