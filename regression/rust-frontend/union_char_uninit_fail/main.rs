union Code {
    letter: char,
    byte: u8,
}

fn main() {
    let c = Code { byte: esbmc::any_u8() };
    let letter = unsafe { c.letter };
    assert!(letter == letter);
}
