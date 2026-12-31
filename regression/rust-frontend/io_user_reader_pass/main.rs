use std::io::{ErrorKind, Read, Result};

// Gives one byte per call, after an interruption.
struct Source {
    byte: u8,
    left: u8,
    interrupt: bool,
}
impl Read for Source {
    fn read(&mut self, buffer: &mut [u8]) -> Result<usize> {
        if self.interrupt {
            self.interrupt = false;
            return Err(ErrorKind::Interrupted.into());
        }
        if self.left == 0 {
            return Ok(0);
        }
        buffer[0] = self.byte;
        self.left -= 1;
        Ok(1)
    }
}

fn main() {
    let x = esbmc::any_u8();
    let mut source = Source {
        byte: x,
        left: 3,
        interrupt: true,
    };
    let mut buffer = [0u8; 2];
    assert!(source.read_exact(&mut buffer).is_ok());
    assert!(buffer == [x, x]);
    match source.read_exact(&mut buffer) {
        Ok(()) => unreachable!(),
        Err(e) => assert!(e.kind() == ErrorKind::UnexpectedEof),
    }
}
