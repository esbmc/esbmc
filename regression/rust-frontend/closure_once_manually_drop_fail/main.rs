// `h` is a copy of the closure in `g`: its call frees the box that the drop of `g`
// frees again.
use std::mem::ManuallyDrop;
fn run<F: FnOnce() -> u32>(f: F) -> u32 {
    f()
}
fn main() {
    let b = Box::new(1u32);
    let mut g = ManuallyDrop::new(move || *b);
    let h = unsafe { ManuallyDrop::take(&mut g) };
    assert!(run(h) == 1);
    unsafe { ManuallyDrop::drop(&mut g) };
}
