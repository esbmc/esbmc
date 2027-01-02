// A `String` becomes a `Box<dyn Error>` and a `Box<dyn Error + Send + Sync>`.
use std::error::Error;

fn check(x: u8) -> Result<u8, Box<dyn Error>> {
    if x < 5 {
        let mut text = String::from("a");
        text.push((b'a' + x) as char);
        return Err(text.into());
    }
    Ok(x)
}
fn shared(x: u8) -> Result<u8, Box<dyn Error + Send + Sync>> {
    if x < 7 {
        return Err(String::from("b"))?;
    }
    if x == 7 {
        return Err("c".into());
    }
    Ok(x)
}

fn main() {
    let x = esbmc::any_u8();
    assert!(check(x).is_err() == (x < 5));
    assert!(shared(x).is_err() == (x < 7), "shared");
}
