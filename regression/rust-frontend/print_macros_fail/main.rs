fn main() {
    let a = esbmc::any_u8();
    println!("a = {}", a);
    assert!(a != 200);
}
