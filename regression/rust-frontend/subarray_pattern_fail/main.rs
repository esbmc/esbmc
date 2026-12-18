fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [x, y, 7];
    let [_, rest @ ..] = a;
    assert!(rest[1] == 7);
    assert!(rest[0] == x);
}
