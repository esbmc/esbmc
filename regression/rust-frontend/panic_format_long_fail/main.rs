fn main() {
    let x = esbmc::any_i16();
    if x < -300 {
        // A literal piece of 128 bytes or more has a two-byte length.
        panic!("{x}: long message long message long message long message long message long message long message long message long message long message end");
    }
}
