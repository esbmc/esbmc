use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("p")
    }
}
fn main() {
    let width = 65536;
    println!("{}{:2$}", P, 7, width);
}
