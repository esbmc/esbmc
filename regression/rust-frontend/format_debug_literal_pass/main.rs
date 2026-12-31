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
    if esbmc::any_bool() {
        assert!(format!("{:?}", Secret(0)) == "[a\"b]");
    } else {
        assert!(format!("{:03?}", Secret(3)) == "Secret { key: <hidden>, low: 001 }");
    }
}
