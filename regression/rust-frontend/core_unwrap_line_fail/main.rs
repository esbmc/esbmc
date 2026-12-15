fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 200);
    let a = x.checked_add(50).unwrap();
    let b = a.checked_mul(2).unwrap();
    assert!(b >= 100);
}
