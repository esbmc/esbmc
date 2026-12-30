fn main() {
    let (a, b, carry) = (esbmc::any_u8(), esbmc::any_u8(), esbmc::any_bool());
    let (_, out) = a.carrying_add(b, carry);
    assert!(out == a.checked_add(b).is_none());
}
