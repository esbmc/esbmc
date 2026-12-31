// A box per element. The boxes of `u64`s reuse the buffer of the `Vec`.
fn main() {
    let x = esbmc::any_u8();
    let from_array: Vec<Box<u8>> = [x, 2].into_iter().map(Box::new).collect();
    assert!(from_array.len() == 2 && *from_array[0] == x && *from_array[1] == 2);
    let y = esbmc::any_u64();
    let in_place: Vec<Box<u64>> = vec![y, 3].into_iter().map(Box::new).collect();
    assert!(in_place.len() == 2 && *in_place[0] == y && *in_place[1] == 3);
}
