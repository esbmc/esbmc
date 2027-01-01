use std::cell::Cell;
use std::mem::MaybeUninit;

struct Count<'a>(&'a Cell<u8>);

impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let n = Cell::new(0);
    let mut buf = [
        MaybeUninit::new(Count(&n)),
        MaybeUninit::new(Count(&n)),
        MaybeUninit::uninit(),
    ];
    unsafe { buf[..2].assume_init_drop() };
    assert!(n.get() == 2);
}
