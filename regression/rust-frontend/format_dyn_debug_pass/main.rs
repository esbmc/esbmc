use std::fmt::Debug;

#[derive(Debug)]
struct Point(u8, bool);

fn main() {
    let objects: [&dyn Debug; 3] = [&Point(1, true), &"a", &Some(2u8)];
    let text = format!("{objects:?}");
    assert!(text == "[Point(1, true), \"a\", Some(2)]");
    let object = objects[0];
    let text = format!("{object:#?}");
    assert!(text == "Point(\n    1,\n    true,\n)");
}
