use std::{borrow::Cow, error::Error};

fn main() {
    let e = Box::<dyn Error>::from(Cow::Borrowed("text"));
    assert!(e.source().is_none());
}
