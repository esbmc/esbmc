fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 99);
    let texts: Vec<String> = [x, 7].iter().map(|n| n.to_string()).collect();
    assert!(texts[0].len() == 3 && texts[1] == "7");
    let texts: Vec<String> = [-1i32, 20].iter().map(ToString::to_string).collect();
    assert!(texts[0] == "-1" && texts[1] == "20");
}
