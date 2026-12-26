fn main() {
    let x = esbmc::any_u8();
    let v = vec![Box::new(x), Box::new(3)];
    let r: Result<[Box<u8>; 2], Vec<Box<u8>>> = v.try_into();
    match r {
        Ok(s) => assert!(*s[0] == x && *s[1] == 3),
        Err(_) => panic!(),
    }
}
