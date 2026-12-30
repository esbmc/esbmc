use std::cell::Cell;

fn main() {
    let a = Cell::new(1u8);
    let freed = Box::into_raw(Box::new(Cell::new(2u8)));
    unsafe {
        drop(Box::from_raw(freed));
        a.swap(&*freed);
    }
}
