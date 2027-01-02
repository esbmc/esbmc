fn main() {
    let name = "tag";
    let owned = String::from("own");
    let n = 105u32;
    assert!(format!("{name}-{n}").as_str() == "tag-105");
    assert!(format!("{owned}{:?}", &&-7isize).as_str() == "own-7");
    assert!(format!("{1}{0}{1}", 1, 2).as_str() == "212");
}
