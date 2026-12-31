fn describe(id: Option<u16>) -> String {
    match id {
        Some(n) => format!("tag-{n}"),
        None => format!("{}", "none"),
    }
}
fn main() {
    let mut line = describe(Some(12));
    line.push_str(&format!("/{}", describe(None)));
    assert!(line.as_str() == "tag-12/none");
    assert!(!format!("{:?}", esbmc::any_u64()).is_empty());
}
