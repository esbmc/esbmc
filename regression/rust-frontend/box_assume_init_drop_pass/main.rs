use std::cell::Cell;

struct Count<'a>(&'a Cell<u8>);

impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let n = Cell::new(0);
    // A `MaybeUninit` drops nothing.
    let mut b = Box::<Count>::new_uninit();
    b.write(Count(&n));
    drop(b);
    assert!(n.get() == 0);
    let mut b = Box::<Count>::new_uninit();
    b.write(Count(&n));
    drop(unsafe { b.assume_init() });
    assert!(n.get() == 1);
}
