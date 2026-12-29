use std::cell::Cell;
fn count<T>() -> u8 {
    thread_local! { static C: Cell<u8> = const { Cell::new(0) }; }
    C.set(C.get() + 1);
    C.get()
}
fn main() {
    assert!(count::<u8>() == 1);
    assert!(count::<u16>() == 2);
}
