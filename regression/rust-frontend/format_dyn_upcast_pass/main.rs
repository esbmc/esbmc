use std::error::Error;
use std::fmt::{Debug, Display};

fn main() {
    let error: Box<dyn Error> = "text".into();
    let shown: &dyn Display = &*error;
    assert!(shown.to_string() == "text");
    let debugged: &dyn Debug = &*error;
    let text = format!("{debugged:?}");
    assert!(text == "\"text\"");
}
