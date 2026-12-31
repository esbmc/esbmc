// alloc transmutes the box back to `dyn Error + Send` when the types differ.
use std::{error::Error, fmt};

fn main() {
    let e: Box<dyn Error + Send> = Box::new(fmt::Error);
    assert!(e.downcast::<fmt::Error>().is_ok());
}
