fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 9);
    let texts: Vec<String> = [x, 7].iter().map(ToString::to_string).collect();
    assert!(texts[0].len() == 2);
}
