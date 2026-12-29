fn main() {
    let a = esbmc::any_i8();
    esbmc::assume(a != i8::MIN);
    let r = unsafe { a.unchecked_neg() };
    assert!(r == 0 - a);
    assert!(r as i16 == -(a as i16));

    let b = esbmc::any_i128();
    esbmc::assume(b != i128::MIN);
    assert!(unsafe { b.unchecked_neg() } == 0 - b);
}
