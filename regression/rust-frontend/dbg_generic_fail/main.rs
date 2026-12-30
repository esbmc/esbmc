use std::fmt::{self, Debug};

struct Odd(u8);
impl Debug for Odd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 % 2 == 1);
        f.write_str("odd")
    }
}
fn log<T: Debug>(value: T) -> T {
    dbg!(value)
}
fn main() {
    let n = log(esbmc::any_u8());
    let odd = [Odd(n | 2)];
    log(&odd);
}
