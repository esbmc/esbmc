fn letter(x: u8) -> char {
    esbmc::requires(|| x < 26);
    (b'a' + x) as char
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 26);
    let c = letter(x) as u32;
    assert!(c <= 0x10FFFF && !(0xD800..=0xDFFF).contains(&c));
}
