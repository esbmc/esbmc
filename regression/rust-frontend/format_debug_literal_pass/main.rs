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
    assert!(format!("{:?}", Secret(0)) == "[a\"b]");
    let x = esbmc::any_u8();
    esbmc::assume(x > 1 && x % 2 == 1);
    assert!(format!("{:?}", Secret(x)) == "Secret { key: <hidden>, low: 1 }");
    assert!(format!("{:03?}", Secret(2)) == "Secret { key: <hidden>, low: 000 }");
}
