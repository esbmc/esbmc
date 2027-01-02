// The size of the allocation is symbolic.
use std::rc::Rc;

fn main() {
    let (n, i) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(i < n && n <= 1 << 20);
    let a: Rc<[u32]> = unsafe { Rc::new_zeroed_slice(n).assume_init() };
    let p = Rc::into_raw(a);
    let a = unsafe { Rc::from_raw(p) };
    assert!(a.len() == n && a[i] == 0);
}
