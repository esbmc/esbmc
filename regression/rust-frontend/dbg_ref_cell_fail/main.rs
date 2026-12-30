use std::cell::RefCell;

fn main() {
    let cell = dbg!(RefCell::new(1u8));
    *dbg!(&cell).borrow_mut() = esbmc::any_u8() / 2;
    assert!(*cell.borrow() < 127);
}
