use std::cell::RefCell;

fn main() {
    let cell = dbg!(RefCell::new(esbmc::any_u8()));
    *dbg!(&cell).borrow_mut() /= 2;
    assert!(*cell.borrow() < 127);
}
