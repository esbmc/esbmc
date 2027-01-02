// The `transmute` that alloc's `downcast` contains, written in the crate.
use std::{error::Error, fmt, mem};

fn main() {
    let e: Box<dyn Error> = Box::new(fmt::Error);
    let e = unsafe { mem::transmute::<Box<dyn Error>, Box<dyn Error + Send>>(e) };
    assert!(e.is::<fmt::Error>());
}
