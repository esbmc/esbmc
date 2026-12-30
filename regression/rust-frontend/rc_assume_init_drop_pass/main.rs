use std::cell::Cell;
use std::rc::Rc;

struct Count<'a>(&'a Cell<u8>);

impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let n = Cell::new(0);
    let mut r = Rc::<Count>::new_uninit();
    Rc::get_mut(&mut r).unwrap().write(Count(&n));
    let r = unsafe { r.assume_init() };
    let other = Rc::clone(&r);
    drop(r);
    assert!(n.get() == 0);
    drop(other);
    assert!(n.get() == 1);
}
