use std::cell::Cell;

fn main() {
    let x = Cell::new(5u32);
    let read = (move || {
        let p = x.as_ptr();
        unsafe { *p = 1 };
        x.get()
    })();
    assert!(read == 1);
}
