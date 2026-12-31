use std::fmt::Write;

struct Log {
    text: String,
    lines: u8,
}
impl Log {
    fn add(&mut self, n: u8) -> std::fmt::Result {
        self.lines += 1;
        writeln!(self.text, "{}:{n}", self.lines)
    }
}
fn put<W: Write>(out: &mut W, b: bool) -> std::fmt::Result {
    write!(out, "{b}")?;
    out.write_char(',')?;
    out.write_str("z")
}
fn main() {
    let mut log = Log {
        text: String::new(),
        lines: 0,
    };
    put(&mut log.text, false).unwrap();
    let _ = log.add(6);
    assert!(log.text.len() == 11);
}
