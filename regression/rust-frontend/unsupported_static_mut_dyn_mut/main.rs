trait Count {
    fn next(&mut self) -> u8;
}
struct Counter(u8);
impl Count for Counter {
    fn next(&mut self) -> u8 {
        self.0 += 1;
        self.0
    }
}
static mut COUNT: &mut (dyn Count + Sync) = &mut Counter(3);

fn main() {
    unsafe {
        assert!(COUNT.next() == 4);
        assert!(COUNT.next() == 5);
    }
}
