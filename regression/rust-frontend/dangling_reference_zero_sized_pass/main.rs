struct Empty;

fn main() {
    let address = 8usize;
    let p = &raw const address;
    // A reference to a zero-sized value needs no allocation.
    let _unit = unsafe { p.cast::<&()>().read() };
    let _empty = unsafe { p.cast::<&Empty>().read() };
    let array = unsafe { p.cast::<&[u64; 0]>().read() };
    assert!(array.is_empty());
}
