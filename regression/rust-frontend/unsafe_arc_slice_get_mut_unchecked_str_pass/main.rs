#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let mut a: Arc<str> = Arc::from("a1b");
    let b = a.clone();
    unsafe { Arc::get_mut_unchecked(&mut a) }.make_ascii_uppercase();
    assert!(b.as_bytes() == b"A1B" && a.len() == 3);
}
