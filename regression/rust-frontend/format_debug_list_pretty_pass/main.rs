fn main() {
    let empty: [bool; 0] = [];
    assert!(format!("{empty:#?}") == "[]");
    let s = format!("{:#?}", [[true], [false]]);
    assert!(s == "[\n    [\n        true,\n    ],\n    [\n        false,\n    ],\n]");
}
