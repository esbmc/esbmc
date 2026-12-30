fn main() {
    let (a, b, borrow) = (esbmc::any_u8(), esbmc::any_u8(), esbmc::any_bool());
    let (_, out) = a.borrowing_sub(b, borrow);
    assert!(out == (a < b));
}
