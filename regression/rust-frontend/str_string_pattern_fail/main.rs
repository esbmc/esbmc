fn main() {
    let mut p = String::from("a");
    if esbmc::any_bool() {
        p.push('c');
    }
    assert!("abc".starts_with(&p));
}
