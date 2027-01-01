use std::cell::Cell;

extern "C" {
    fn fill(x: &mut Cell<u32>);
}

fn main() {
    let mut x = Cell::new(1);
    unsafe { fill(&mut x) };
    assert!(x.get() != 6);
}
