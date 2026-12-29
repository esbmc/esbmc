use std::cell::Cell;

fn main() {
    let (a, b) = (Cell::new((1u8, 10u32)), Cell::new((2u8, 20u32)));
    let other = if esbmc::any_bool() { &a } else { &b };
    let same = std::ptr::eq(other, &a);
    a.swap(other);
    assert!(a.get() == if same { (1, 10) } else { (2, 20) });
    assert!(b.get() == if same { (2, 20) } else { (1, 10) });
}
