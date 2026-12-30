fn main() {
    let most = 2;
    assert!(format!("{:.most$}|{:.*}|{:.0$}", 1, 3, "abcd", "é→x").as_str() == "1|abc|é");
    assert!(format!("{:.*}{:.*}", 1, "ab", 0, 'c').as_str() == "a");
    // A width and a precision, given in either order.
    assert!(format!("{:>1$.2$}|{:<3$.1$}", "xyz", 3, 1, 2).as_str() == "  x|3 ");
    assert!(format!("{:*^w$.p$}", "xyz", p = most, w = 5).as_str() == "*xy**");
    // The largest one.
    assert!(format!("{:.*}", 65535, "abc").as_str() == "abc");
}
