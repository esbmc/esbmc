use std::io::{Error, ErrorKind};

fn main() {
    let kind = if esbmc::any_bool() {
        ErrorKind::InvalidInput
    } else {
        ErrorKind::InvalidData
    };
    let e = Error::from(kind);
    assert!(e.kind() != ErrorKind::InvalidInput);
}
