union Code {
    letter: char,
    number: u32,
}

fn main() {
    let number = esbmc::any_u32();
    esbmc::assume(number < 128);
    let c = Code { number };
    unsafe { assert!(c.letter != 'z') };
}
