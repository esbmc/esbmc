use std::cell::Cell;

fn main() {
    let bytes = [Cell::new(1u8), Cell::new(2), Cell::new(3)];
    let start = &raw const bytes as *const Cell<u8>;
    let (first, second) = unsafe { (start as *const Cell<[u8; 2]>, start.add(1) as *const Cell<[u8; 2]>) };
    unsafe { (*first).swap(&*second) };
}
