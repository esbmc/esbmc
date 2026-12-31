use std::io::{Error, ErrorKind};

fn main() {
    let e = Error::new(ErrorKind::Other, "message");
    assert!(e.kind() == ErrorKind::Other);
}
