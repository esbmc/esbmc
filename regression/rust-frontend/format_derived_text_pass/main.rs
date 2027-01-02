#![allow(dead_code)]

#[derive(Debug)]
struct Person {
    name: String,
    title: Option<&'static str>,
    initial: char,
}
fn main() {
    let p = Person {
        name: String::from("A \"B\""),
        title: Some("Dr\n"),
        initial: '\'',
    };
    let text = format!("{p:?}");
    assert!(text == "Person { name: \"A \\\"B\\\"\", title: Some(\"Dr\\n\"), initial: '\\'' }");
}
