use std::io::{Error, ErrorKind};

fn main() {
    let e = Error::from_raw_os_error(esbmc::any_i32());
    assert!(e.kind() != ErrorKind::AlreadyExists);
}
