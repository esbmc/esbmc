fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let v = vec![&a, &b];
    let r: Result<[&u8; 2], Vec<&u8>> = v.try_into();
    match r {
        Ok(s) => assert!(*s[0] == a && *s[1] == b),
        Err(_) => panic!(),
    }
}
