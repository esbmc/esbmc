use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("p")
    }
}
fn main() {
    println!("{:.1}", P);
}
