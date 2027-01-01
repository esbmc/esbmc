use std::cell::RefCell;

fn main() {
    let (a, b) = (RefCell::new('a'), RefCell::new('b'));
    let x = esbmc::any_u32();
    unsafe { *(a.as_ptr() as *mut u32) = x };
    a.swap(&b);
    *b.borrow_mut() = 'c';
    assert!(*a.borrow() == 'b' && *b.borrow() == 'c');
}
