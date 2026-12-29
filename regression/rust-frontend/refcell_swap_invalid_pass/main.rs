use std::cell::RefCell;

fn main() {
    let (a, b) = (RefCell::new('a'), RefCell::new('b'));
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xd800);
    unsafe { *(a.as_ptr() as *mut u32) = x };
    a.swap(&b);
    assert!(*a.borrow() == 'b' && *b.borrow() as u32 == x);
}
