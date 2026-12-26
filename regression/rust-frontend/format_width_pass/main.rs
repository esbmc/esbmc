fn main() {
    let (small, negative, wide) = (42u8, -7i32, u64::MAX);
    assert!(format!("{small:5}|{small:<5}|{small:^5}").as_str() == "   42|42   | 42  ");
    assert!(format!("{small:05}|{negative:05}|{negative:*<5}").as_str() == "00042|-0007|-7***");
    assert!(format!("{small:+}|{small:+05}|{small:#4?}").as_str() == "+42|+0042|  42");
    // The width is a minimum, and `0` takes precedence over the alignment.
    assert!(format!("{wide:4}|{small:<04}").as_str() == "18446744073709551615|0042");
}
