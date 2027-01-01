const CLASSES: [fn(char) -> bool; 2] = [char::is_alphabetic, char::is_numeric];

fn main() {
    let c = esbmc::any_char();
    let class = CLASSES[usize::from(esbmc::any_bool())];
    assert!(!class(c) || c.is_alphanumeric());
}
