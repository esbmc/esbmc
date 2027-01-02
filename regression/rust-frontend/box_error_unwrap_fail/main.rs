use std::error::Error;

fn check(n: u8) -> Result<u8, Box<dyn Error>> {
    if n > 9 {
        Err("large")?
    }
    Ok(n)
}
// The text of the error in the panic message is not modelled.
fn main() {
    let text = check(10).unwrap_err().to_string();
    assert!(text == "large");
    check(esbmc::any_u8()).unwrap();
}
