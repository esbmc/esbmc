fn main() {
    let (n, zero, negative) = (0xBEu8, 0u32, -2i8);
    assert!(format!("{n:x}{n:X}").as_str() == "beBE");
    assert!(format!("{n:o} {n:b}").as_str() == "276 10111110");
    assert!(format!("{zero:x}{zero:#b}").as_str() == "00b0");
    // A negative number has the digits of its two's complement.
    assert!(format!("{negative:x} {negative:+x}").as_str() == "fe +fe");
    assert!(format!("{n:#06x} {n:#6x} {:02x}", &10u64).as_str() == "0x00be   0xbe 0a");
}
