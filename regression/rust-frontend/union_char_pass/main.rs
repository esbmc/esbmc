union Code {
    letter: char,
    number: u32,
}

fn main() {
    let number = esbmc::any_u32();
    esbmc::assume(number < 0xd800);
    let c = Code { number };
    assert!(unsafe { c.letter } as u32 == number);
    let c = Code { letter: 'a' };
    assert!(unsafe { c.number } == 97);
}
