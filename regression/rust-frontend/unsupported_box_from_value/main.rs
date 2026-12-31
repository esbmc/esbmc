fn main() {
    let b = Some(esbmc::any_u8()).map(Box::from).unwrap();
    let _: u8 = *b;
}
