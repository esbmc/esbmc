#[derive(Debug)]
struct P(u8);
fn main() {
    assert!(format!("{:?}", P(1)) == "P(1)");
}
