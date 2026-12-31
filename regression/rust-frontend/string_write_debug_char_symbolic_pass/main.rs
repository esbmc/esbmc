use std::fmt::Write;

fn main() {
    let c = char::from(b'a' + esbmc::any_u8() % 4);
    let mut out = String::from("k=");
    assert!(write!(out, "{:?}{c:?}", "\t").is_ok());
    assert!(out.len() == 9 && &out[..6] == "k=\"\\t\"");
    assert!(out.as_bytes()[7] >= b'a');
}
