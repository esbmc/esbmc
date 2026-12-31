use std::io::{Result, Write};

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
    let room = esbmc::any_usize();
    esbmc::assume(room <= 2);
    let mut sink = Sink { sum: 0, room };
    assert!(sink.write_all(&[1, 2]).is_ok());
}
