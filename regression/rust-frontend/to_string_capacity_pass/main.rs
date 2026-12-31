// alloc reserves the most digits for a signed integer, but copies the text of an unsigned one.
fn main() {
    let (a, b) = (esbmc::any_i8(), esbmc::any_u8());
    assert!(a.to_string().capacity() == if a < 0 { 4 } else { 3 });
    let text = b.to_string();
    assert!(text.capacity() == text.len());
    assert!(5i64.to_string().capacity() == 19 && (-5i64).to_string().capacity() == 20);
}
