use std::cell::Cell;
use std::mem::ManuallyDrop;

struct Add<'a>(&'a Cell<u32>, u32);
impl Drop for Add<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

fn main() {
    let calls = Cell::new(0);
    {
        let mut first = ManuallyDrop::new(Add(&calls, 1));
        let _second = Add(&calls, 2);
        unsafe { ManuallyDrop::drop(&mut first) };
        assert!(calls.get() == 1);
    }
    assert!(calls.get() == 121);
}
