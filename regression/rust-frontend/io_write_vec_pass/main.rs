use std::io::Write;

fn put<W: Write>(out: &mut W, x: u8) -> std::io::Result<usize> {
    let n = out.write(&[x, 2])?;
    out.write_all(&[3])?;
    out.flush()?;
    Ok(n)
}

fn main() {
    let x = esbmc::any_u8();
    let mut v = vec![9];
    let n = put(&mut v, x);
    assert!(n.is_ok());
    assert!(matches!(n, Ok(2)));
    assert!(v == [9, x, 2, 3]);
}
