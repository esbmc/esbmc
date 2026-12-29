fn main() {
    let width = 4;
    assert!(format!("{:>width$}|{:<1$}|{:*^2$}", 7u8, 3, 6).as_str() == "   7|3  |**6***");
    assert!(format!("{:#0w$x}{:+w$}", 10, 5, w = width + 2).as_str() == "0x000a    +5");
    // One argument is a value and a width.
    assert!(format!("{0:0$}", 3usize).as_str() == "  3");
    // The next argument is the one after the last placeholder's.
    assert!(format!("{:2$}{}{:1$}", 'a', 2, 3).as_str() == "a  2 3");
    // The capacity grows as with a constant width.
    assert!(format!("{:>width$}", 7u8).capacity() == 8);
}
