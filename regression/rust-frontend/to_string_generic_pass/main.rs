fn texts<T: ToString, U: ToString>(a: T, b: U) -> [String; 2] {
    [a.to_string(), b.to_string()]
}
fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 10);
    let [a, b] = texts(x, &"ab");
    assert!(a.len() == 1 && a.as_bytes()[0] == b'0' + x && b == "ab");
    let [a, b] = texts('c', &&&true);
    assert!(a == "c" && b == "true");
}
