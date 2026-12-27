use std::fmt::Write;

struct Count(usize);
impl Write for Count {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 += s.len();
        Ok(())
    }
}
fn main() {
    let mut count = Count(0);
    write!(count, "{}", 10u8).unwrap();
    assert!(count.0 == 1);
}
