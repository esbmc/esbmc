#![feature(get_mut_unchecked)]
// `b` points to the same bytes as `bool`s, and 2 is not one.
use std::sync::Arc;

fn main() {
    let mut a: Arc<[u8]> = Arc::from([0, 1].as_slice());
    let b = unsafe { Arc::from_raw(Arc::into_raw(a.clone()) as *const [bool]) };
    unsafe { Arc::get_mut_unchecked(&mut a)[1] = 2 };
    let x = b[1];
    assert!(x || !x);
}
