use std::io::{Error, ErrorKind};

fn check(x: u8) -> Result<u8, Error> {
    match x {
        0 => Err(ErrorKind::NotFound.into()),
        1 => Err(Error::from(ErrorKind::OutOfMemory)),
        2 => Err(Error::from_raw_os_error(x as i32 - 3)),
        _ => Ok(x),
    }
}

fn main() {
    let x = esbmc::any_u8();
    match check(x) {
        Ok(y) => assert!(y > 2),
        Err(e) => {
            let kind = e.kind();
            assert!((x == 0) == (kind == ErrorKind::NotFound));
            assert!((x == 1) == (kind == ErrorKind::OutOfMemory));
            assert!(e.raw_os_error() == if x == 2 { Some(-1) } else { None });
        }
    }
}
