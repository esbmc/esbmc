// The pointee holds a `()` but is not zero-sized, so the write needs memory.
fn main() {
    let mut a = [(7u8, ()); 2];
    let end = unsafe { a.as_mut_ptr().add(2) };
    unsafe { end.write((1, ())) };
}
