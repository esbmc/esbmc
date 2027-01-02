mod std {
    pub mod str {
        pub mod pattern {
            pub struct StrSearcher<'a, 'b> {
                pub haystack: &'a str,
                pub needle: &'b str,
            }
            impl<'a, 'b> StrSearcher<'a, 'b> {
                pub fn new(haystack: &'a str, needle: &'b str) -> Self {
                    assert!(needle.is_empty());
                    StrSearcher { haystack, needle }
                }
            }
        }
    }
}

fn main() {
    std::str::pattern::StrSearcher::new("a", "b");
}
