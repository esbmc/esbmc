#[derive(Clone, Copy)]
struct Span {
    from: u32,
    to: u32,
}

fn length(s: Span) -> u32 {
    esbmc::requires(|| s.from <= s.to);
    esbmc::ensures(|r: &u32| s.from + *r == s.to);
    s.to - s.from
}

fn main() {
    length(Span { from: esbmc::any_u32(), to: esbmc::any_u32() });
}
