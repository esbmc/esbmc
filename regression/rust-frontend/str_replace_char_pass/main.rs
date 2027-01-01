fn main() {
    assert!("\u{e9}".replace('\u{e9}', "e") == "e");
}
