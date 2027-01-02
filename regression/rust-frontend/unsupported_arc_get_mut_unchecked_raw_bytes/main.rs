#![feature(get_mut_unchecked)]
// Undefined behaviour through `a`, whose type is another: a `str` is UTF-8.
use std::sync::Arc;

fn main() {
    let a: Arc<str> = Arc::from("ab");
    let p = Arc::into_raw(a.clone()) as *const [u8; 2];
    let mut b = unsafe { Arc::from_raw(p) };
    unsafe { Arc::get_mut_unchecked(&mut b)[0] = 0xff };
    assert!(a.len() == 2);
}
