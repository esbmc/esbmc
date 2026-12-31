fn main() {
    let s = String::from("ab");
    std::mem::forget(s.clone());
}
