struct Counter<T> {
    step: T,
    limit: usize,
}
impl<T: Copy + Into<usize>> Counter<T> {
    fn next(&self, now: usize) -> usize {
        esbmc::requires(|| now <= self.limit && self.limit < 1000);
        esbmc::ensures(|r: &usize| *r <= self.limit);
        let next = now + self.step.into();
        if next > self.limit { self.limit } else { next }
    }
}
fn main() {
    let now = esbmc::any_usize();
    Counter { step: 3u8, limit: 10 }.next(now);
    Counter { step: 3u16, limit: 20 }.next(now);
}
