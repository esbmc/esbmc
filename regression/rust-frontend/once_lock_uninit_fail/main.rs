use std::sync::OnceLock;

fn main() {
    let cell: OnceLock<u64> = OnceLock::new();
    let value = (&raw const cell).cast::<u64>();
    let read = unsafe { value.read() };
    assert!(read == read);
}
