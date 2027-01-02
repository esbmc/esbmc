use std::cell::{Cell, RefCell};
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    On(u8),
}
mod log {
    thread_local! { pub static LEVEL: super::Cell<super::Mode> = const { super::Cell::new(super::Mode::On(3)) }; }
}
thread_local! {
    static NAME: RefCell<&'static str> = RefCell::new("before");
    static KIND: Cell<&'static str> = const { Cell::new("x") };
    static BUF: Cell<[u16; 3]> = const { Cell::new([1, 2, 3]) };
}
fn main() {
    NAME.with(|n| {
        assert!(n.borrow().len() == 6);
        *n.borrow_mut() = "after";
    });
    NAME.with(|n| assert!(n.borrow().len() == 5));
    assert!(KIND.get().len() == 1);
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(BUF.get()[i] == i as u16 + 1);
    assert!(log::LEVEL.get() == Mode::On(3));
    log::LEVEL.set(Mode::Off);
    assert!(log::LEVEL.get() == Mode::Off);
}
