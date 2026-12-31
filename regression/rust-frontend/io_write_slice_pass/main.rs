use std::io::{ErrorKind, Write};

fn main() {
    let x = esbmc::any_u8();
    let mut buffer = [9u8; 3];
    let mut out: &mut [u8] = &mut buffer;
    assert!(out.write(&[x]).unwrap() == 1);
    assert!(out.len() == 2);
    // Writes what fits, then reports that nothing more does.
    match out.write_all(&[1, 2, 3]) {
        Ok(()) => unreachable!(),
        Err(e) => assert!(e.kind() == ErrorKind::WriteZero),
    }
    assert!(out.write(&[4]).unwrap() == 0);
    assert!(buffer == [x, 1, 2]);
}
