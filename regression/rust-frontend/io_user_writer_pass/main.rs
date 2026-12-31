use std::io::{ErrorKind, Result, Write};

// Takes one byte per call.
struct Sink {
    sum: u32,
    room: usize,
}
impl Write for Sink {
    fn write(&mut self, bytes: &[u8]) -> Result<usize> {
        if self.room == 0 {
            return Ok(0);
        }
        self.sum += u32::from(bytes[0]);
        self.room -= 1;
        Ok(1)
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn main() {
    let x = esbmc::any_u8();
    let mut sink = Sink { sum: 0, room: 2 };
    assert!(sink.write_all(&[x, 1]).is_ok());
    assert!(sink.sum == u32::from(x) + 1);
    match sink.write_all(&[1]) {
        Ok(()) => unreachable!(),
        Err(e) => assert!(e.kind() == ErrorKind::WriteZero),
    }
}
