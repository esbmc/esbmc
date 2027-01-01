// The `Rc` that the closure holds is dropped once. Core calls the closure.
use std::rc::Rc;
fn main() {
    let n = esbmc::any_u8();
    let shared = Rc::new(n);
    let kept = Rc::clone(&shared);
    let g = move |x: u8| x ^ *shared;
    let some = esbmc::any_bool();
    let value = if some { Some(1) } else { None };
    assert!(Rc::strong_count(&kept) == 2);
    assert!(value.map_or(n ^ 1, g) == n ^ 1);
    assert!(Rc::strong_count(&kept) == 1);
}
