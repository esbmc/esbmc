use std::fmt::Write;

fn main() {
    let names = ["a", "bcd"];
    let width = names[0].len().max(names[1].len());
    let mut out = String::new();
    for name in names {
        write!(out, "{name:<width$}|").unwrap();
    }
    write!(out, "{:.*}", 1, "xy").unwrap();
    assert!(out.as_str() == "a  |bcd|x");
}
