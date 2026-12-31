use std::io::{Error, ErrorKind};

fn main() {
    let errno = esbmc::any_i32();
    let e = Error::from_raw_os_error(errno);
    assert!(e.raw_os_error() == Some(errno));
    let kind = e.kind();
    // ENOENT, EPERM, EACCES and EINTR.
    assert!((kind == ErrorKind::NotFound) == (errno == 2));
    assert!((kind == ErrorKind::PermissionDenied) == (errno == 1 || errno == 13));
    assert!((kind == ErrorKind::Interrupted) == (errno == 4));
}
