use std::fmt::Display;

fn label<T: Display>(value: T) -> String {
    format!("<{value}>")
}
fn main() {
    let labels = [label(3u8), label("x"), label(String::from("yz"))];
    assert!(labels[0].as_str() == "<3>");
    assert!(labels[1].as_str() == "<x>");
    assert!(labels[2].as_str() == "<yz>");
}
