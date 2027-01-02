use std::error::Error;

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    if n > 100 {
        Err("large")?
    }
    Ok(n)
}
fn main() {
    let n = esbmc::any_u8();
    match check(n) {
        Ok(m) => assert!(m == n && n <= 100),
        Err(error) => {
            let text = error.to_string();
            assert!(text == "\"large\"");
        }
    }
}
