use std::fmt;
use std::rc::Rc;

struct Even(u8);
impl fmt::Display for Even {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 % 2 == 0);
        f.write_str("even")
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n & 2 == 0);
    println!("{} {}", Box::new(String::from("n:")), Rc::new(Box::new(Even(n))));
}
