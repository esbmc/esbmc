#![feature(allocator_api)]
use std::alloc::Global;
use std::cell::Cell;

struct Count<'a>(&'a Cell<u8>);
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let drops = Cell::new(0);
    drop(Box::new_in(Count(&drops), Global));
    drop(Box::try_new_in(Count(&drops), Global));
    assert!(drops.get() == 2);
}
