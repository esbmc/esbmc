use std::fmt;

struct Inner(u8);
impl fmt::Display for Inner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", 10 / self.0)
    }
}
struct Outer(Inner);
impl fmt::Display for Outer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        println!("inner: {}", self.0);
        f.write_str("outer")
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 0);
    println!("{}", Outer(Inner(n)));
}
