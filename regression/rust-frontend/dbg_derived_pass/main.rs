use std::fmt;

struct Inner(u8);
impl fmt::Debug for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(10 / self.0 <= 10);
        f.write_str("inner")
    }
}
#[derive(Debug)]
struct Outer {
    inner: Option<Inner>,
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 0);
    let outer = dbg!(Outer { inner: Some(Inner(n)) });
    assert!(outer.inner.is_some());
}
