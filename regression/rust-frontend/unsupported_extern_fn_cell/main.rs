use std::cell::Cell;

extern "C" {
    fn fill(out: &Cell<u32>);
}

fn main() {
    let x = Cell::new(1);
    unsafe { fill(&x) };
    assert!(x.get() == 1);
}
