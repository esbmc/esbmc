#[derive(Clone)]
enum Id {
    Named(String),
    Number(u8),
}
fn main() {
    let x = esbmc::any_u8();
    let id = if x > 9 {
        Id::Named(String::from("ab"))
    } else {
        Id::Number(x)
    };
    match id.clone() {
        Id::Named(name) => assert!(x > 9 && name.len() == 2 && name.as_bytes()[1] == b'b'),
        Id::Number(n) => assert!(n == x && n <= 9),
    }
}
