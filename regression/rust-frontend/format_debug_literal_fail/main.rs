use std::fmt;

struct Secret(u8);
impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.debug_list().entry(&format_args!("a\"b")).finish();
        }
        f.debug_struct("Secret")
            .field("key", &format_args!("<hidden>"))
            .field("low", &(self.0 & 1))
            .finish()
    }
}
fn main() {
    let s = format!("{:12?}", Secret(0));
    assert!(s.len() == 14);
}
