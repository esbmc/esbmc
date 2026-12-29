use std::fmt;

struct Percent(u8);
#[automatically_derived]
impl fmt::Debug for Percent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 <= 100);
        f.write_str("percent")
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 100);
    println!("{:?}", Percent(n));
}
