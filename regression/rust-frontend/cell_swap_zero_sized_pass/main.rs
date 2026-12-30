use std::cell::Cell;

fn main() {
    let (a, b) = (Cell::new(()), Cell::new(()));
    a.swap(&b);
    a.swap(&a);
    let cells = [Cell::new([0u32; 0]), Cell::new([])];
    cells[0].swap(&cells[1]);
    assert!(cells[0].get().is_empty());
}
