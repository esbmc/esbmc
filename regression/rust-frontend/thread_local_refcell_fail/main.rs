use std::cell::RefCell;
thread_local! {
    static POINT: RefCell<(u8, u8)> = RefCell::new((1, 2));
}
fn main() {
    let x = esbmc::any_u8();
    POINT.with_borrow(|p| {
        if x == p.1 {
            POINT.with(|q| assert!(q.try_borrow_mut().is_ok()));
        }
    });
}
