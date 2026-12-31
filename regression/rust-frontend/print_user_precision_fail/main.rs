use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(f.precision() == Some(1) && f.width().is_none());
        f.write_str("p")
    }
}
fn main() {
    println!("{:.1}", P);
    println!("{:.2}", P);
}
