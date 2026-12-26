fn main() {
    let n = esbmc::any_i8();
    let s = format!("{n}");
    assert!(s != "-128");
}
