use std::cell::Cell;

fn main() {
    let bytes = [Cell::new(1u8), Cell::new(2), Cell::new(3), Cell::new(4)];
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i <= 2);
    let first = &raw const bytes as *const Cell<[u8; 2]>;
    let second = unsafe { (&raw const bytes as *const Cell<u8>).add(i) } as *const Cell<[u8; 2]>;
    unsafe { (*first).swap(&*second) };
}
