#![feature(get_mut_unchecked)]
// A `str` can hold a zero anywhere, a `CStr` ends in its only one.
use std::ffi::CStr;
use std::sync::Arc;

fn main() {
    let c: Arc<CStr> = Arc::default();
    let mut s: Arc<str> = Arc::from("a");
    unsafe { Arc::get_mut_unchecked(&mut s) }.make_ascii_uppercase();
    assert!(c.to_bytes().is_empty() && s.len() == 1);
}
