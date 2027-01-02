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
    let mut a = MaybeUninit::new(Count(&n));
    let b = MaybeUninit::new(Count(&n));
    unsafe { a.assume_init_drop() };
    assert!(n.get() == 1);
    drop(unsafe { b.assume_init() });
    assert!(n.get() == 2);
}
