fn main() {
    let x = esbmc::any_u8();
    let a = Some((x, Box::new(x), String::from("ab")));
    let mut b = a.clone();
    if let Some((n, boxed, text)) = &mut b {
        *n = 1;
        **boxed = 2;
        text.push('c');
    }
    let (n, boxed, text) = a.unwrap();
    assert!(n == x && *boxed == x && text.len() == 2);
    let (n, boxed, text) = b.unwrap();
    assert!(n == 1 && *boxed == 2 && text.len() == 3);
}
