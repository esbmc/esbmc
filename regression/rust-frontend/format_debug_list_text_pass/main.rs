fn main() {
    assert!(format!("{:?}", ["a\n", "\"b"]) == "[\"a\\n\", \"\\\"b\"]");
    assert!(format!("{:#?}", ['\'']) == "[\n    '\\'',\n]");
}
