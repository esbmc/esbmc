#![feature(get_mut_unchecked)]
// Undefined behaviour through `a`, whose type is another: a `str` is UTF-8.
use std::sync::Arc;

fn main() {
    let a: Arc<str> = Arc::from("ab");
    let mut b: Arc<[u8]> = a.clone().into();
    unsafe { Arc::get_mut_unchecked(&mut b)[0] = 0xff };
    assert!(a.len() == 2);
}
