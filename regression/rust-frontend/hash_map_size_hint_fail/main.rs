use std::collections::HashMap;

struct Entries(u8);
impl Iterator for Entries {
    type Item = (u8, u8);
    fn next(&mut self) -> Option<(u8, u8)> {
        None
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        assert!(self.0 > 0);
        (0, None)
    }
}
fn main() {
    let m: HashMap<u8, u8> = Entries(0).collect();
    assert!(m.is_empty());
}
