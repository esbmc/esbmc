use std::cell::Cell;
thread_local! {
    static A: Cell<u8> = Cell::new(1);
    static B: Cell<u8> = Cell::new(1);
}
fn main() {
    let a = A.with(|c| c as *const Cell<u8> as usize);
    let b = B.with(|c| c as *const Cell<u8> as usize);
    assert!(a != b);
    A.set(esbmc::any_u8());
    assert!(A.with(|c| c as *const Cell<u8> as usize) == a);
    assert!(A.try_with(|c| c.get()).is_ok());
}
