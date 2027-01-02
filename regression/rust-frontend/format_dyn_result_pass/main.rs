use std::fmt::{self, Display};

struct Broken(bool);
impl Display for Broken {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 {
            Err(fmt::Error)
        } else {
            Ok(())
        }
    }
}
fn main() {
    let broken = Broken(false);
    let object: &dyn Display = &broken;
    assert!(object.to_string().is_empty());
}
