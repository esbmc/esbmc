use std::cell::Cell;
use std::mem::ManuallyDrop;

// Runs a closure once, when it goes out of scope.
struct Defer<F: FnOnce()>(ManuallyDrop<F>);
impl<F: FnOnce()> Drop for Defer<F> {
    fn drop(&mut self) {
        let run = unsafe { ManuallyDrop::take(&mut self.0) };
        run();
    }
}

fn main() {
    let x = esbmc::any_u8();
    let last = Cell::new(0);
    {
        let _defer = Defer(ManuallyDrop::new(|| last.set(x)));
        last.set(1);
    }
    assert!(last.get() == x);
}
