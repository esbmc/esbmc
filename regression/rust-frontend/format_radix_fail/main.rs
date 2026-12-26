fn main() {
    let n = 10u8;
    // The prefix counts towards the width.
    assert!(format!("{n:#04x}").as_str() == "0x000a");
}
