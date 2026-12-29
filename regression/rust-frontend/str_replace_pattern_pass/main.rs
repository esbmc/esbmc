fn main() {
    assert!("a1b2".replace(['1', '2'], "") == "ab");
    assert!("a1b2".replace(&['a', 'b'][..], "xy") == "xy1xy2");
    assert!("a1b2".replace(|c: char| c.is_ascii_digit(), "#") == "a#b#");
}
