use std::error::Error;

fn main() {
    let e = Box::<dyn Error>::from("text");
    assert!(e.to_string() == "text");
}
