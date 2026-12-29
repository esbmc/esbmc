use std::fmt;

struct P(u8);

impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        assert!(self.0 != 7);
        write!(f, "{}", self.0)
    }
}

fn main() {
    let p = P(esbmc::any_u8());
    println!("p = {}", p);
}
