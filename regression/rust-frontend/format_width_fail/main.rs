fn main() {
    let n = -7i32;
    // The sign counts towards the width.
    assert!(format!("{n:05}").as_str() == "-00007");
}
