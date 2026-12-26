fn main() {
    let name = String::from("tag");
    let (n, b, c) = (-300i16, true, 'é');
    assert!(format!("{name}-{n}: {b} ü {c}") == "tag--300: true ü é");
    let (t, m) = ("a", &&7u32);
    assert!(format!("{0}{1}{0}", t, m) == "a7a");
}
