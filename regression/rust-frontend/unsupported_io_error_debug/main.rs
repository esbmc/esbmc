use std::io::{Error, ErrorKind};

fn main() {
    let text = format!("{:?}", Error::from(ErrorKind::NotFound));
    assert!(text == "Kind(NotFound)");
}
