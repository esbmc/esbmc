use std::cell::RefCell;
thread_local! {
    static POINT: RefCell<(u8, u8)> = RefCell::new((1, 2));
}
fn main() {
    let x = esbmc::any_u8();
    POINT.with_borrow(|p| assert!(p.0 == 1 && p.1 == 2));
    POINT.with_borrow_mut(|p| p.1 = x);
    POINT.with(|p| assert_eq!(*p.borrow(), (1, x)));
    assert!(POINT.replace((7, 8)).1 == x);
    assert!(POINT.take() == (7, 8));
    assert!(POINT.with_borrow(|p| p.0) == 0);
}
