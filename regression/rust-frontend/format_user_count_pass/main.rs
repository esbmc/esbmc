use std::fmt;

struct Pair(u8, &'static str);
impl fmt::Display for Pair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width = f.width().unwrap_or(1);
        write!(f, "{:0width$}:{:.*}", self.0, f.precision().unwrap_or(1), self.1)
    }
}
#[derive(Debug)]
struct P(u8, u8);

fn main() {
    let (w, p) = (3, 2);
    assert!(format!("{:w$.p$}", Pair(7, "abc")).as_str() == "007:ab");
    assert!(format!("{:.*}|{}", 0, Pair(7, "abc"), Pair(8, "abc")).as_str() == "7:|8:a");
    // The fields of a derived impl inherit the width.
    assert!(format!("{:w$?}", P(1, 23)).as_str() == "P(  1,  23)");
}
