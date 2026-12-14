struct Noisy {
    v: u8,
}

impl Drop for Noisy {
    fn drop(&mut self) {
        self.v = 0;
    }
}

fn consume<T>(_x: T) {}

fn main() {
    consume(Noisy { v: 1 });
}
