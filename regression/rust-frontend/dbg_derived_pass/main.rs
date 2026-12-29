use std::fmt;

struct Inner(u8);
impl fmt::Debug for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", 10 / self.0)
    }
}
#[derive(Debug)]
struct Outer {
    text: &'static str,
    inner: Option<Inner>,
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 1);
    let inner = if n > 0 { Some(Inner(n - 1)) } else { None };
    let outer = dbg!(Outer { text: "a", inner });
    assert!(outer.text.len() == 1);
    assert!(outer.inner.is_some() == (n > 0));
}
