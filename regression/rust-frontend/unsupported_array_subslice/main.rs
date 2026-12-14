fn main() {
    let a = [1u8, 2, 3];
    let [_, rest @ ..] = a;
    assert!(rest[0] == 2);
}
