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
    let mut array = ManuallyDrop::new([Add(&calls, 1), Add(&calls, 2), Add(&calls, 3)]);
    let slice: &mut ManuallyDrop<[Add]> = &mut array;
    unsafe { ManuallyDrop::drop(slice) };
    assert!(calls.get() == 123);
}
