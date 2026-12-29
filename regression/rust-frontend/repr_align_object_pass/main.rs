// Locals, statics and dangling pointers are aligned as `repr(align)` asks, also
// when the aligned type is a field.
use std::ptr::NonNull;
#[repr(align(64))]
struct A(u8);
struct B {
    x: u8,
    a: A,
}
static S: A = A(3);
fn aligned<T>(p: *const T, align: usize) -> bool {
    p as usize % align == 0
}
fn main() {
    let x: u8 = esbmc::any_u8();
    let a = A(x);
    assert!(aligned(&raw const a, 64));
    let b = B { x, a: A(x) };
    assert!(aligned(&raw const b, 64) && aligned(&raw const b.a, 64));
    let c = [A(1), A(x)];
    assert!(aligned(&raw const c[1], 64));
    assert!(aligned(&raw const S, 64));
    assert!(aligned(NonNull::<A>::dangling().as_ptr(), 64));
    assert!(a.0 == b.x && b.a.0 == c[1].0 && c[0].0 == 1 && S.0 == 3);
}
