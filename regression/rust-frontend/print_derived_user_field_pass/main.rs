use std::fmt;

struct Percent(u8);
impl fmt::Debug for Percent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 <= 100);
        f.write_str("percent")
    }
}
#[derive(Debug)]
struct Load {
    cores: [Option<Percent>; 2],
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 100);
    println!("{:?}", Load { cores: [None, Some(Percent(n))] });
}
