fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    esbmc::assume(a.checked_add(b).is_some());
    esbmc::assume(a.checked_mul(b).is_some());
    esbmc::assume(a >= b);
    let s = unsafe { a.unchecked_add(b) };
    let p = unsafe { a.unchecked_mul(b) };
    let d = unsafe { a.unchecked_sub(b) };
    assert!(s == a + b);
    assert!(p == a * b);
    assert!(d == a - b);
    let x = esbmc::any_i8();
    let y = esbmc::any_i8();
    esbmc::assume(x.checked_mul(y).is_some());
    assert!(unsafe { x.unchecked_mul(y) } == x * y);
}
