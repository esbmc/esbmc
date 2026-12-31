fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 99);
    let texts: Vec<String> = [x, 7].iter().map(|n| n.to_string()).collect();
    assert!(texts[0].len() == 3 && texts[1] == "7");
}
