#[derive(Debug)]
enum Error {
    Zero,
    TooBig(u8),
}

fn check(x: u8) -> Result<u8, Error> {
    if x == 0 {
        Err(Error::Zero)
    } else if x > 200 {
        Err(Error::TooBig(x))
    } else {
        Ok(x)
    }
}

fn main() {
    let x = esbmc::any_u8();
    if x != 0 && x <= 200 {
        assert!(check(x).unwrap() == x);
        assert!(check(x).expect("in range") == x);
        assert!(Some(x).expect("some") == x);
    } else {
        let e = check(x).unwrap_err();
        assert!(matches!(e, Error::Zero) == (x == 0));
        match check(x).expect_err("out of range") {
            Error::TooBig(y) => assert!(y == x && x > 200),
            Error::Zero => assert!(x == 0),
        }
    }
}
