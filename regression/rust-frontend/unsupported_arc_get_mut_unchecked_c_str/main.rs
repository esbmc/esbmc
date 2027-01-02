#![feature(get_mut_unchecked)]
// Undefined behaviour through `a`, whose type is another: a `CStr` ends in a zero.
use std::ffi::CStr;
use std::sync::Arc;

fn main() {
    let a: Arc<CStr> = Arc::default();
    let p = Arc::into_raw(a.clone()) as *const [u8];
    let mut b = unsafe { Arc::from_raw(p) };
    unsafe { Arc::get_mut_unchecked(&mut b)[0] = 1 };
    assert!(a.to_bytes().len() == 0);
}
