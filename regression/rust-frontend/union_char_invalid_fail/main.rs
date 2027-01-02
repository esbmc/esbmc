union Code {
    letter: char,
    number: u32,
}

fn main() {
    let number = esbmc::any_u32();
    esbmc::assume(number < 0xd801);
    let c = Code { number };
    let letter = unsafe { c.letter };
    assert!(letter as u32 == number);
}
