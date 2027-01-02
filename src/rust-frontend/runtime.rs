#![deny(unsafe_code)]

// The frontend replaces every call to an `any_*` function with a nondet value.
pub fn any_bool() -> bool {
    false
}
pub fn any_u8() -> u8 {
    0
}
pub fn any_u16() -> u16 {
    0
}
pub fn any_u32() -> u32 {
    0
}
pub fn any_u64() -> u64 {
    0
}
pub fn any_u128() -> u128 {
    0
}
pub fn any_usize() -> usize {
    0
}
pub fn any_i8() -> i8 {
    0
}
pub fn any_i16() -> i16 {
    0
}
pub fn any_i32() -> i32 {
    0
}
pub fn any_i64() -> i64 {
    0
}
pub fn any_i128() -> i128 {
    0
}
pub fn any_isize() -> isize {
    0
}
pub fn any_char() -> char {
    '\0'
}
pub fn any_f32() -> f32 {
    0.0
}
pub fn any_f64() -> f64 {
    0.0
}

pub fn assume(condition: bool) {
    assert!(condition);
}

/// States, right before a loop, what holds whenever control reaches its head.
/// `--loop-invariant-check` proves it and then uses it in place of unwinding.
/// Without such an option ESBMC ignores it. Run natively, it is asserted.
pub fn loop_invariant<F: Fn() -> bool>(invariant: F) {
    assert!(invariant());
}

/// Whether two pointers point into one object. The driver lowers the calls.
#[doc(hidden)]
#[inline(never)]
pub fn same_object(_a: *const (), _b: *const ()) -> bool {
    unimplemented!()
}

/// core's check that the ranges of `copy_nonoverlapping` and of a swap do not overlap.
pub mod ranges {
    // Two objects do not overlap. A pointer that is dangling or leaves its object is
    // reported by the accesses that follow.
    #[inline]
    pub fn disjoint(a: *const (), b: *const (), size: usize, count: usize) -> bool {
        let size = size.checked_mul(count).expect("the size overflows a usize");
        !crate::same_object(a, b) || a.addr().abs_diff(b.addr()) >= size
    }
}

/// The `unsafe` functions that make a `str`, called from the crate: std's own, after an
/// assertion of their documented contract, which std does not check.
#[allow(unsafe_code)]
pub mod utf8 {
    use std::slice::SliceIndex;

    // How many bytes the character that starts with `byte` has, or 0 if none does.
    #[inline]
    fn width(byte: u8) -> usize {
        let within = |least, most| usize::from((least <= byte) & (byte <= most));
        within(0, 0x7f) + 2 * within(0xc2, 0xdf) + 3 * within(0xe0, 0xef) + 4 * within(0xf0, 0xf4)
    }

    #[inline]
    fn continues(byte: u8) -> bool {
        byte & 0xc0 == 0x80
    }

    // `text` is UTF-8 if and only if this holds for each `i`: `text[i]` starts a character
    // that is complete, or continues one that starts at most 3 bytes before.
    #[inline]
    fn valid_at(text: &[u8], i: usize) -> bool {
        let after = |n: usize| if n < text.len() - i { text[i + n] } else { 0 };
        let covers = |n: usize| i >= n && width(text[i - n]) > n;
        let byte = text[i];
        if continues(byte) {
            return covers(1) || covers(2) || covers(3);
        }
        // The second byte of table 3-7 of the Unicode standard.
        let least = if byte == 0xe0 {
            0xa0
        } else if byte == 0xf0 {
            0x90
        } else {
            0x80
        };
        let most = if byte == 0xed {
            0x9f
        } else if byte == 0xf4 {
            0x8f
        } else {
            0xbf
        };
        let (width, second) = (width(byte), after(1));
        width == 1
            || width > 1
                && least <= second
                && second <= most
                && (width < 3 || continues(after(2)))
                && (width < 4 || continues(after(3)))
    }

    // An arbitrary index instead of a loop, so that the text may have any length.
    #[inline]
    fn check(text: &[u8]) {
        let i = crate::any_usize();
        if i < text.len() {
            assert!(
                valid_at(text, i),
                "from_utf8_unchecked requires valid UTF-8"
            );
        }
    }

    #[inline]
    pub unsafe fn from_utf8_unchecked(text: &[u8]) -> &str {
        check(text);
        unsafe { std::str::from_utf8_unchecked(text) }
    }

    #[inline]
    pub unsafe fn from_utf8_unchecked_mut(text: &mut [u8]) -> &mut str {
        check(text);
        unsafe { std::str::from_utf8_unchecked_mut(text) }
    }

    #[inline]
    pub unsafe fn string(bytes: Vec<u8>) -> String {
        check(&bytes);
        unsafe { String::from_utf8_unchecked(bytes) }
    }

    pub unsafe fn get_unchecked<I: SliceIndex<str>>(text: &str, range: I) -> &I::Output {
        match text.get(range) {
            Some(part) => part,
            None => panic!("str::get_unchecked requires a range between characters of the string"),
        }
    }

    pub unsafe fn get_unchecked_mut<I: SliceIndex<str>>(
        text: &mut str,
        range: I,
    ) -> &mut I::Output {
        match text.get_mut(range) {
            Some(part) => part,
            None => panic!("str::get_unchecked requires a range between characters of the string"),
        }
    }
}

/// States, at the start of a function, what its callers must ensure.
/// `--enforce-contract` assumes it and `--replace-call-with-contract` checks it.
/// Without such an option ESBMC ignores it. Run natively, it is asserted.
pub fn requires<F: Fn() -> bool>(condition: F) {
    assert!(condition());
}

/// States, at the start of a function, what holds of its result when it returns. The
/// parameters have the values they were called with.
pub fn ensures<R, F: Fn(&R) -> bool>(_condition: F) {}

/// What the driver calls to evaluate the clauses of a contract.
pub mod contract {
    pub fn requires<F: Fn() -> bool>(condition: F) -> bool {
        condition()
    }
    pub fn ensures<R, F: Fn(&R) -> bool>(condition: F, result: &R) -> bool {
        condition(result)
    }
}

/// The classes of a `char` after the last ASCII one, and the case mappings of every
/// `char`, in place of core's lookups in its Unicode tables.
pub mod unicode {
    // Neither a loop nor a branch, as in `in_escaped_range`. Each range is its first and
    // last character. Of those after `every second`, as where the cases alternate, only
    // the characters an even distance from the first are in the class.
    macro_rules! class {
        ($name:ident: $($first:literal $last:literal,)*
         every second: $($even_first:literal $even_last:literal,)*) => {
            #[inline]
            pub fn $name(c: char) -> bool {
                let c = c as u32;
                let mut found = false;
                $(found |= ($first <= c) & (c <= $last);)*
                $(found |= ($even_first <= c) & (c <= $even_last) & ((c ^ $even_first) & 1 == 0);)*
                found
            }
        };
    }
    // The characters that `c` maps to, followed by `\0` if they are fewer. A range has
    // the offset of the first of them, and the other two if `to several`.
    macro_rules! mapping {
        ($name:ident: $($first:literal $last:literal $offset:literal,)*
         every second: $($even_first:literal $even_last:literal $even_offset:literal,)*
         to several: $($several_first:literal $several_last:literal $several_offset:literal
            $second:literal $third:literal,)*) => {
            #[inline]
            pub fn $name(c: char) -> [char; 3] {
                let c = c as u32;
                let (mut offset, mut second, mut third) = (0i32, '\0', '\0');
                $(offset = select(($first <= c) & (c <= $last), $offset, offset);)*
                $(offset = select(
                    ($even_first <= c) & (c <= $even_last) & ((c ^ $even_first) & 1 == 0),
                    $even_offset,
                    offset,
                );)*
                $(
                    let found = ($several_first <= c) & (c <= $several_last);
                    offset = select(found, $several_offset, offset);
                    second = select(found, $second, second);
                    third = select(found, $third, third);
                )*
                let first = char::from_u32(c.wrapping_add(offset as u32));
                [first.unwrap(), second, third]
            }
        };
    }
    use std::hint::select_unpredictable as select;
    include!("classes.rs");
}

/// What `format!`, and `write!` to a `String`, append for each argument. The driver
/// replaces their calls into alloc with calls of these, since rustc exports no MIR for
/// core's formatting code. An argument without an impl of `Append` is rejected.
/// `flags`, `width` and `precision` are those of core's `FormattingOptions`; the driver
/// rejects a fill that is not ASCII.
pub mod format {
    use std::fmt;

    /// Appends each piece that core writes for the argument. `style` is the letter of
    /// the radix, `?` for `Debug` or `d`.
    pub trait Append {
        fn append<O: Output>(&self, out: &mut O, style: u8, flags: u32, width: u16, precision: u16);
    }
    pub trait Output {
        /// Announces an argument of at most `most` bytes, a constant unless it is text of
        /// a symbolic length or an argument gives its width.
        fn expect(&mut self, _most: usize) {}
        fn write(&mut self, piece: &[u8]);
        /// Writes a piece byte by byte: best if it is short and of constant length.
        #[inline]
        fn write_literal(&mut self, piece: &[u8]) {
            self.write(piece);
        }
        fn write_byte(&mut self, byte: u8);
        /// Writes `count <= width` bytes, a piece each. `width` bounds the loop, and
        /// is constant unless an argument gives it.
        fn fill(&mut self, byte: u8, count: usize, width: usize) {
            let mut i = 0;
            while i < width {
                if i < count {
                    self.write_byte(byte);
                }
                i += 1;
            }
        }
        /// Writes the last `count` of `digits`, one piece.
        fn write_digits(&mut self, digits: &[u8], count: usize);
        /// Writes the first `count` bytes of `text`, one piece. The length of `text`
        /// bounds the loop, except in the fields of `{:#?}`.
        fn write_prefix(&mut self, text: &[u8], count: usize);
    }
    /// The buffer of a user's `String`, for `write!`. It has to grow when and as much as
    /// in std: a pointer into it, or its capacity, tells.
    impl Output for Vec<u8> {
        #[inline]
        fn write(&mut self, piece: &[u8]) {
            self.extend_from_slice(piece);
        }
        // Grows as `write` does, but does not compare the addresses of the two objects,
        // which is expensive for the solvers.
        #[inline]
        fn write_literal(&mut self, piece: &[u8]) {
            self.reserve(piece.len());
            let mut i = 0;
            while i < piece.len() {
                self.push(piece[i]);
                i += 1;
            }
        }
        #[inline]
        fn write_byte(&mut self, byte: u8) {
            self.push(byte);
        }
        // Grows once, as for one piece. A copy of a symbolic length would be expensive.
        #[inline]
        #[allow(unsafe_code)]
        fn write_digits(&mut self, digits: &[u8], count: usize) {
            self.reserve(count);
            let len = self.len();
            let start = self.as_mut_ptr();
            let skipped = digits.len() - count;
            let mut i = 0;
            while i < digits.len() {
                if i >= skipped {
                    // SAFETY: there is room for `count` more bytes.
                    unsafe { start.add(len + (i - skipped)).write(digits[i]) };
                }
                i += 1;
            }
            // SAFETY: they are written.
            unsafe { self.set_len(len + count) };
        }
        #[inline]
        #[allow(unsafe_code)]
        fn write_prefix(&mut self, text: &[u8], count: usize) {
            self.reserve(count);
            let len = self.len();
            let start = self.as_mut_ptr();
            let mut i = 0;
            while i < text.len() {
                if i < count {
                    // SAFETY: there is room for `count` more bytes.
                    unsafe { start.add(len + i).write(text[i]) };
                }
                i += 1;
            }
            // SAFETY: they are written.
            unsafe { self.set_len(len + count) };
        }
    }
    /// The length and capacity that a `Vec<u8>` would have.
    pub struct Size {
        len: usize,
        capacity: usize,
        // What `len` cannot exceed.
        most: usize,
    }
    impl Size {
        // alloc's `RawVecInner::grow_amortized`.
        #[inline]
        fn grow(&mut self, additional: usize) {
            self.len += additional;
            if self.len > self.capacity {
                self.capacity = (self.capacity * 2).max(self.len).max(8);
            }
        }
    }
    impl Output for Size {
        #[inline]
        fn expect(&mut self, most: usize) {
            self.most += most;
        }
        #[inline]
        fn write(&mut self, piece: &[u8]) {
            self.grow(piece.len());
        }
        #[inline]
        fn write_byte(&mut self, _: u8) {
            self.grow(1);
        }
        #[inline]
        fn write_digits(&mut self, _: &[u8], count: usize) {
            self.grow(count);
        }
        #[inline]
        fn write_prefix(&mut self, _: &[u8], count: usize) {
            self.grow(count);
        }
    }

    /// The text of a `format!`, in room of a constant size if `expect` gets one, as a
    /// symbolic index into an object of a symbolic size is expensive for Z3.
    pub struct Text {
        room: Vec<u8>,
        len: usize,
        capacity: usize,
    }
    impl Output for Text {
        #[inline]
        fn write(&mut self, piece: &[u8]) {
            self.write_digits(piece, piece.len());
        }
        #[inline]
        fn write_byte(&mut self, byte: u8) {
            self.room[self.len] = byte;
            self.len += 1;
        }
        #[inline]
        fn fill(&mut self, byte: u8, count: usize, width: usize) {
            let mut i = 0;
            while i < width {
                if i < count {
                    self.room[self.len + i] = byte;
                }
                i += 1;
            }
            self.len += count;
        }
        #[inline]
        fn write_digits(&mut self, digits: &[u8], count: usize) {
            let skipped = digits.len() - count;
            let mut i = 0;
            while i < digits.len() {
                if i >= skipped {
                    self.room[self.len + (i - skipped)] = digits[i];
                }
                i += 1;
            }
            self.len += count;
        }
        #[inline]
        fn write_prefix(&mut self, text: &[u8], count: usize) {
            let mut i = 0;
            while i < text.len() {
                if i < count {
                    self.room[self.len + i] = text[i];
                }
                i += 1;
            }
            self.len += count;
        }
    }

    /// The size of the empty `String` that `format!` starts with, for `literal` bytes
    /// beside the arguments.
    #[inline]
    pub fn size(capacity: usize, literal: usize) -> Size {
        Size {
            len: 0,
            capacity,
            most: literal,
        }
    }
    #[inline]
    pub fn text(size: Size) -> Text {
        Text {
            room: vec![0; size.most],
            len: 0,
            capacity: size.capacity,
        }
    }
    /// Nothing points into the `String` before this, so its buffer is allocated only once,
    /// with the capacity that std's has in the end.
    #[inline]
    #[allow(unsafe_code)]
    pub fn string(text: Text) -> String {
        let mut bytes = Vec::with_capacity(text.capacity);
        let start: *mut u8 = bytes.as_mut_ptr();
        let mut i = 0;
        while i < text.room.len() {
            if i < text.len {
                // SAFETY: the text is not longer than the capacity.
                unsafe { start.add(i).write(text.room[i]) };
            }
            i += 1;
        }
        // SAFETY: the bytes are written, and the pieces are UTF-8.
        unsafe {
            bytes.set_len(text.len);
            String::from_utf8_unchecked(bytes)
        }
    }

    // The flags of `{}`: filled with spaces, no alignment.
    const PLAIN: u32 = 3 << 29 | b' ' as u32;
    const PLUS: u32 = 1 << 21;
    const MINUS: u32 = 1 << 22;
    const ALTERNATE: u32 = 1 << 23;
    const ZERO_PAD: u32 = 1 << 24;
    const HAS_WIDTH: u32 = 1 << 27;
    const HAS_PRECISION: u32 = 1 << 28;
    const LEFT: u32 = 0;
    const RIGHT: u32 = 1;
    const CENTER: u32 = 2;

    // How much of `padding` goes before the text.
    #[inline]
    fn before(padding: usize, flags: u32, default: u32) -> usize {
        let align = match flags >> 29 & 3 {
            3 => default,
            align => align,
        };
        match align {
            LEFT => 0,
            CENTER => padding / 2,
            _ => padding,
        }
    }
    // core's `Formatter::pad`.
    #[inline]
    fn append_text(text: &[u8], out: &mut impl Output, flags: u32, width: u16, precision: u16) {
        let width = usize::from(width);
        let truncated = flags & HAS_PRECISION != 0;
        let most = usize::from(precision);
        let mut chars = 0;
        // The length of the first `most` characters.
        let mut kept = 0;
        if width > 0 || truncated {
            for byte in text {
                chars += usize::from(byte & 0xC0 != 0x80);
                kept += usize::from(chars <= most);
            }
        }
        if truncated {
            chars = chars.min(most);
        }
        let padding = width.saturating_sub(chars);
        let left = before(padding, flags, LEFT);
        out.fill(flags as u8, left, width);
        if truncated {
            out.write_prefix(text, kept);
        } else {
            out.write(text);
        }
        out.fill(flags as u8, padding - left, width);
    }
    // core's `Formatter::pad_integral`.
    #[inline]
    fn append_integral(
        digits: &[u8],
        count: usize,
        out: &mut impl Output,
        sign: &[u8],
        prefix: &[u8],
        flags: u32,
        width: u16,
    ) {
        let width = usize::from(width);
        let len = sign.len() + prefix.len() + count;
        let padding = width.saturating_sub(len);
        let zeros = flags & ZERO_PAD != 0;
        let left = before(padding, flags, RIGHT);
        if !zeros {
            out.fill(flags as u8, left, width);
        }
        out.write_literal(sign);
        out.write_literal(prefix);
        if zeros {
            out.fill(b'0', padding, width);
        }
        out.write_digits(digits, count);
        if !zeros {
            out.fill(flags as u8, padding - left, width);
        }
    }

    // Each writes as many digits as the largest value has to the start of `out`, at
    // constant indices, which Z3 needs, and returns how many follow the leading zeros.
    trait Digits {
        const DECIMAL: usize;
        fn decimal(self, out: &mut [u8]) -> usize;
        fn radix(self, bits: u32, ten: u8, out: &mut [u8]) -> usize;
    }
    macro_rules! digits {
        ($($t:ty)*) => {$(
            impl Digits for $t {
                const DECIMAL: usize = <$t>::MAX.ilog10() as usize + 1;
                #[inline]
                fn decimal(self, out: &mut [u8]) -> usize {
                    let mut rest = self;
                    let mut power = const { (10 as $t).pow(<$t>::MAX.ilog10()) };
                    let mut count = 0;
                    let mut i = 0;
                    while power > 0 {
                        let digit = (rest / power) as u8;
                        rest %= power;
                        out[i] = b'0' | digit;
                        count += usize::from(count > 0 || digit != 0 || power == 1);
                        power /= 10;
                        i += 1;
                    }
                    count
                }
                // The digit after `9` is `ten`.
                #[inline]
                fn radix(self, bits: u32, ten: u8, out: &mut [u8]) -> usize {
                    let most = <$t>::BITS.div_ceil(bits);
                    let mut count = 0;
                    let mut i = 0;
                    while i < most {
                        let digit = (self >> ((most - 1 - i) * bits)) as u8 & ((1 << bits) - 1);
                        out[i as usize] = if digit < 10 { b'0' + digit } else { ten + (digit - 10) };
                        count += usize::from(count > 0 || digit != 0 || i == most - 1);
                        i += 1;
                    }
                    count
                }
            }
        )*};
    }
    digits! { u8 u16 u32 u64 u128 usize }

    macro_rules! integers {
        ($($t:ty => $unsigned:ty, $magnitude:ident;)*) => {$(
            impl Append for $t {
                #[inline]
                fn append<O: Output>(
                    &self,
                    out: &mut O,
                    style: u8,
                    flags: u32,
                    width: u16,
                    _: u16,
                ) {
                    let (prefix, bits, ten): (&[u8], u32, u8) = match style {
                        b'x' => (b"0x", 4, b'a'),
                        b'X' => (b"0x", 4, b'A'),
                        b'o' => (b"0o", 3, 0),
                        b'b' => (b"0b", 1, 0),
                        _ => (b"", 0, 0),
                    };
                    let mut digits = [0; <$t>::BITS as usize];
                    let (count, most) = if bits == 0 {
                        ($magnitude!(*self).decimal(&mut digits), <$unsigned>::DECIMAL)
                    } else {
                        let count = (*self as $unsigned).radix(bits, ten, &mut digits);
                        (count, <$t>::BITS.div_ceil(bits) as usize)
                    };
                    let prefix = if flags & ALTERNATE != 0 { prefix } else { b"" };
                    let positive: &[u8] = if flags & PLUS != 0 { b"+" } else { b"" };
                    #[allow(unused_comparisons)]
                    let negative = bits == 0 && *self < 0;
                    let digits = &digits[..most];
                    out.expect(1 + prefix.len() + most + usize::from(width));
                    if negative {
                        append_integral(digits, count, out, b"-", prefix, flags, width);
                    } else {
                        append_integral(digits, count, out, positive, prefix, flags, width);
                    }
                }
            }
            impl Specialized for $t {
                const MOST: usize = 1 + <$unsigned>::DECIMAL;
                #[inline]
                #[allow(unused_comparisons)]
                fn capacity(&self, len: usize) -> usize {
                    if <$t>::MIN == 0 {
                        return len;
                    }
                    let digits = const { <$t>::MAX.ilog10() as usize + 1 };
                    digits + usize::from(*self < 0)
                }
            }
        )*};
    }
    macro_rules! signed {
        ($n:expr) => {
            $n.unsigned_abs()
        };
    }
    macro_rules! unsigned {
        ($n:expr) => {
            $n
        };
    }
    integers! {
        u8 => u8, unsigned;
        u16 => u16, unsigned;
        u32 => u32, unsigned;
        u64 => u64, unsigned;
        u128 => u128, unsigned;
        usize => usize, unsigned;
        i8 => u8, signed;
        i16 => u16, signed;
        i32 => u32, signed;
        i64 => u64, signed;
        i128 => u128, signed;
        isize => usize, signed;
    }

    // The length of `\u{10ffff}`.
    const LONGEST_ESCAPE: usize = 10;
    // No byte of UTF-8 text becomes more than those of `\u{1f}`.
    const LONGEST_ESCAPE_OF_BYTE: usize = 6;

    // Neither a loop nor a branch: with a symbolic `c`, an index into a table is expensive
    // for Z3, and so is each branch for symex.
    macro_rules! escaped_ranges {
        ($($first:literal $last:literal,)*) => {
            #[inline]
            fn in_escaped_range(c: u32) -> bool {
                let mut found = false;
                $(found |= ($first <= c) & (c <= $last);)*
                found
            }
        };
    }
    include!("escapes.rs");

    // core's `char::escape_debug_ext`, for text between two `quote`: writes the escape of `c`
    // to the end of `out` and returns its length, or 0 if `{:?}` writes `c` itself.
    #[inline]
    fn escape(c: char, quote: char, out: &mut [u8; LONGEST_ESCAPE]) -> usize {
        let letter = match c {
            '\0' => b'0',
            '\t' => b't',
            '\r' => b'r',
            '\n' => b'n',
            '\\' => b'\\',
            _ if c == quote => quote as u8,
            ' '..='~' => return 0,
            _ if c < ' ' || in_escaped_range(c as u32) => {
                return escape_unicode(c as u32, out);
            }
            _ => return 0,
        };
        out[LONGEST_ESCAPE - 2] = b'\\';
        out[LONGEST_ESCAPE - 1] = letter;
        2
    }
    #[inline]
    fn hex_digits(c: u32) -> usize {
        let mut digits = 1;
        let mut i = 1;
        while i < 6 {
            digits += usize::from(c >> (4 * i) != 0);
            i += 1;
        }
        digits
    }
    // Writes `\u{..}` at constant indices from the end, and returns its length.
    #[inline]
    fn escape_unicode(c: u32, out: &mut [u8; LONGEST_ESCAPE]) -> usize {
        let digits = hex_digits(c);
        out[LONGEST_ESCAPE - 1] = b'}';
        let mut i = 1;
        while i < LONGEST_ESCAPE {
            out[LONGEST_ESCAPE - 1 - i] = if i <= digits {
                let digit = (c >> (4 * (i - 1))) as u8 & 15;
                if digit < 10 {
                    b'0' + digit
                } else {
                    b'a' + (digit - 10)
                }
            } else if i == digits + 1 {
                b'{'
            } else if i == digits + 2 {
                b'u'
            } else {
                b'\\'
            };
            i += 1;
        }
        digits + 4
    }
    // The character that starts at `text[i]`, and its length.
    #[inline]
    fn decode(text: &[u8], i: usize) -> (char, usize) {
        let next = |k: usize| u32::from(text[i + k] & 0x3F);
        let first = u32::from(text[i]);
        let (c, len) = if first < 0x80 {
            (first, 1)
        } else if first < 0xE0 {
            ((first & 0x1F) << 6 | next(1), 2)
        } else if first < 0xF0 {
            ((first & 0x0F) << 12 | next(1) << 6 | next(2), 3)
        } else {
            (
                (first & 0x07) << 18 | next(1) << 12 | next(2) << 6 | next(3),
                4,
            )
        };
        (char::from_u32(c).unwrap(), len)
    }
    // core's `Debug` impl for `str`, which ignores the options. It writes the characters
    // between two escapes as one piece. `i` takes every index, whatever the text is, so
    // that text of a constant length does not unwind forever.
    #[inline]
    fn append_quoted(text: &[u8], out: &mut impl Output) {
        out.expect(2 + LONGEST_ESCAPE_OF_BYTE * text.len());
        out.write_byte(b'"');
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            if text[i] & 0xC0 != 0x80 {
                let (c, len) = decode(text, i);
                let mut buffer = [0; LONGEST_ESCAPE];
                let count = escape(c, '"', &mut buffer);
                if count > 0 {
                    out.write_digits(&text[..i], i - start);
                    out.write_digits(&buffer, count);
                    start = i + len;
                }
            }
            i += 1;
        }
        out.write_digits(text, text.len() - start);
        out.write_byte(b'"');
    }

    pub trait Specialized: Append {
        /// The length of the longest text.
        const MOST: usize;
        /// The capacity that alloc gives the `String` of this value, of `len` bytes.
        fn capacity(&self, len: usize) -> usize;
    }
    impl Specialized for bool {
        const MOST: usize = 5;
        #[inline]
        fn capacity(&self, len: usize) -> usize {
            len
        }
    }
    impl Append for bool {
        #[inline]
        fn append<O: Output>(&self, out: &mut O, _: u8, flags: u32, width: u16, precision: u16) {
            // One call for each, so that the length of the text is not symbolic.
            out.expect(5 + usize::from(width));
            if *self {
                append_text(b"true", out, flags, width, precision);
            } else {
                append_text(b"false", out, flags, width, precision);
            }
        }
    }
    #[inline]
    fn append_char(c: char, out: &mut impl Output, flags: u32, width: u16, precision: u16) {
        if flags & HAS_PRECISION != 0 && precision == 0 {
            append_text(b"", out, flags, width, 0);
            return;
        }
        let flags = flags & !HAS_PRECISION;
        let mut buffer = [0; 4];
        // A constant length for each call, as for `bool`.
        match c.encode_utf8(&mut buffer).len() {
            1 => append_text(&buffer[..1], out, flags, width, 0),
            2 => append_text(&buffer[..2], out, flags, width, 0),
            3 => append_text(&buffer[..3], out, flags, width, 0),
            _ => append_text(&buffer, out, flags, width, 0),
        }
    }
    impl Append for char {
        #[inline]
        fn append<O: Output>(
            &self,
            out: &mut O,
            style: u8,
            flags: u32,
            width: u16,
            precision: u16,
        ) {
            if style != b'?' {
                out.expect(4 + usize::from(width));
                append_char(*self, out, flags, width, precision);
                return;
            }
            out.expect(2 + LONGEST_ESCAPE);
            out.write_byte(b'\'');
            let mut buffer = [0; LONGEST_ESCAPE];
            match escape(*self, '\'', &mut buffer) {
                0 => append_char(*self, out, PLAIN, 0, 0),
                count => out.write_digits(&buffer, count),
            }
            out.write_byte(b'\'');
        }
    }
    impl Append for str {
        #[inline]
        fn append<O: Output>(
            &self,
            out: &mut O,
            style: u8,
            flags: u32,
            width: u16,
            precision: u16,
        ) {
            if style == b'?' {
                append_quoted(self.as_bytes(), out);
                return;
            }
            out.expect(self.len() + usize::from(width));
            append_text(self.as_bytes(), out, flags, width, precision);
        }
    }
    impl Append for String {
        #[inline]
        fn append<O: Output>(
            &self,
            out: &mut O,
            style: u8,
            flags: u32,
            width: u16,
            precision: u16,
        ) {
            self.as_str().append(out, style, flags, width, precision);
        }
    }
    macro_rules! references {
        ($($r:ty)*) => {$(
            impl<T: Append + ?Sized> Append for $r {
                fn append<O: Output>(
                    &self,
                    out: &mut O,
                    style: u8,
                    flags: u32,
                    width: u16,
                    precision: u16,
                ) {
                    (**self).append(out, style, flags, width, precision);
                }
            }
        )*};
    }
    references! { &T &mut T }

    /// Stands for core's `Formatter`, whose output is always the buffer of a `String`
    /// here. The driver redirects the type and its methods by name. A method that is
    /// missing here is rejected.
    pub struct Formatter<'a> {
        out: &'a mut Vec<u8>,
        flags: u32,
        width: u16,
        precision: u16,
        // How many of core's `PadAdapter`s surround the output: the fields of `{:#?}`.
        depth: usize,
        // The length of the output when the innermost of them was made.
        start: usize,
    }
    impl Formatter<'_> {
        // Each `PadAdapter` indents after a newline, and before its first text. That text
        // follows a newline unless a builder is used again after `finish`. All but the
        // innermost have been written through, as the first field writes a newline.
        #[inline]
        fn indent(&mut self) {
            if self.depth == 0 {
                return;
            }
            let len = self.out.len();
            if self.out[len - 1] == b'\n' {
                let mut i = 0;
                while i < self.depth {
                    self.out.write_literal(b"    ");
                    i += 1;
                }
            } else if len == self.start {
                self.out.write_literal(b"    ");
            }
        }
        #[inline]
        fn deeper(&mut self) -> Formatter<'_> {
            Formatter {
                start: self.out.len(),
                out: self.out,
                flags: self.flags,
                width: self.width,
                precision: self.precision,
                depth: self.depth + 1,
            }
        }
        #[inline]
        pub fn write_str(&mut self, text: &str) -> fmt::Result {
            self.write(text.as_bytes());
            Ok(())
        }
        #[inline]
        pub fn write_char(&mut self, c: char) -> fmt::Result {
            c.append(self, b'd', PLAIN, 0, 0);
            Ok(())
        }
        #[inline]
        pub fn pad(&mut self, text: &str) -> fmt::Result {
            let (flags, width, precision) = (self.flags, self.width, self.precision);
            append_text(text.as_bytes(), self, flags, width, precision);
            Ok(())
        }
        #[inline]
        pub fn fill(&self) -> char {
            char::from(self.flags as u8)
        }
        #[inline]
        pub fn align(&self) -> Option<fmt::Alignment> {
            match self.flags >> 29 & 3 {
                LEFT => Some(fmt::Alignment::Left),
                RIGHT => Some(fmt::Alignment::Right),
                CENTER => Some(fmt::Alignment::Center),
                _ => None,
            }
        }
        #[inline]
        pub fn width(&self) -> Option<usize> {
            if self.flags & HAS_WIDTH != 0 {
                Some(usize::from(self.width))
            } else {
                None
            }
        }
        #[inline]
        pub fn precision(&self) -> Option<usize> {
            if self.flags & HAS_PRECISION != 0 {
                Some(usize::from(self.precision))
            } else {
                None
            }
        }
        #[inline]
        pub fn sign_plus(&self) -> bool {
            self.flags & PLUS != 0
        }
        #[inline]
        pub fn sign_minus(&self) -> bool {
            self.flags & MINUS != 0
        }
        #[inline]
        pub fn alternate(&self) -> bool {
            self.flags & ALTERNATE != 0
        }
        #[inline]
        pub fn sign_aware_zero_pad(&self) -> bool {
            self.flags & ZERO_PAD != 0
        }
    }
    impl Output for Formatter<'_> {
        #[inline]
        fn write(&mut self, piece: &[u8]) {
            if self.depth == 0 {
                self.out.write(piece);
            } else {
                self.write_literal(piece);
            }
        }
        #[inline]
        fn write_literal(&mut self, piece: &[u8]) {
            if self.depth == 0 {
                self.out.write_literal(piece);
                return;
            }
            let mut start = 0;
            let mut end = 0;
            while end < piece.len() {
                end += 1;
                if end == piece.len() || piece[end - 1] == b'\n' {
                    self.indent();
                    self.out.write_literal(&piece[start..end]);
                    start = end;
                }
            }
        }
        #[inline]
        fn write_byte(&mut self, byte: u8) {
            self.indent();
            self.out.write_byte(byte);
        }
        #[inline]
        fn write_digits(&mut self, digits: &[u8], count: usize) {
            self.indent();
            self.out.write_digits(digits, count);
        }
        #[inline]
        fn write_prefix(&mut self, text: &[u8], count: usize) {
            if self.depth == 0 {
                self.out.write_prefix(text, count);
            } else {
                self.write_literal(&text[..count]);
            }
        }
    }
    /// An output that an impl of a formatting trait can write to.
    pub trait Sink: Output {
        fn formatter(&mut self, flags: u32, width: u16, precision: u16) -> Formatter<'_>;
    }
    impl Sink for Vec<u8> {
        #[inline]
        fn formatter(&mut self, flags: u32, width: u16, precision: u16) -> Formatter<'_> {
            Formatter {
                out: self,
                flags,
                width,
                precision,
                depth: 0,
                start: 0,
            }
        }
    }
    impl Sink for Formatter<'_> {
        #[inline]
        fn formatter(&mut self, flags: u32, width: u16, precision: u16) -> Formatter<'_> {
            Formatter {
                out: self.out,
                flags,
                width,
                precision,
                depth: self.depth,
                start: self.start,
            }
        }
    }

    /// Stand for core's builders of the same names. Their `field` or `entry` takes a
    /// `&dyn Debug`, for which the driver calls these with the type of the value.
    pub struct DebugStruct<'a, 'b> {
        fmt: &'a mut Formatter<'b>,
        result: fmt::Result,
        has_fields: bool,
    }
    pub struct DebugTuple<'a, 'b> {
        fmt: &'a mut Formatter<'b>,
        result: fmt::Result,
        fields: usize,
        empty_name: bool,
    }
    /// The implementation of `DebugList` and `DebugSet`, which differ in the brackets.
    struct DebugInner<'a, 'b> {
        fmt: &'a mut Formatter<'b>,
        result: fmt::Result,
        has_fields: bool,
    }
    impl DebugInner<'_, '_> {
        #[inline]
        fn entry<T: fmt::Debug + ?Sized>(&mut self, entry: &T) {
            if self.result.is_ok() {
                self.result = self.write_entry(entry);
            }
            self.has_fields = true;
        }
        /// `end` is one piece, as in core.
        #[inline]
        fn close(&mut self, end: &str) -> fmt::Result {
            if self.result.is_ok() {
                self.fmt.write_literal(end.as_bytes());
            }
            self.result
        }
        #[inline]
        fn write_entry<T: fmt::Debug + ?Sized>(&mut self, entry: &T) -> fmt::Result {
            if self.fmt.alternate() {
                if !self.has_fields {
                    self.fmt.write_literal(b"\n");
                }
                let mut f = self.fmt.deeper();
                debug_value(entry, &mut f)?;
                f.write_literal(b",\n");
                return Ok(());
            }
            if self.has_fields {
                self.fmt.write_literal(b", ");
            }
            debug_value(entry, self.fmt)
        }
    }
    macro_rules! sequence_builders {
        ($($builder:ident $new:ident $open:literal $close:literal)*) => {$(
            pub struct $builder<'a, 'b> {
                inner: DebugInner<'a, 'b>,
            }
            impl<'b> Formatter<'b> {
                #[inline]
                pub fn $new<'a>(&'a mut self) -> $builder<'a, 'b> {
                    self.write_literal($open.as_bytes());
                    $builder {
                        inner: DebugInner {
                            fmt: self,
                            result: Ok(()),
                            has_fields: false,
                        },
                    }
                }
            }
            impl $builder<'_, '_> {
                #[inline]
                pub fn entry<T: fmt::Debug + ?Sized>(&mut self, entry: &T) -> &mut Self {
                    self.inner.entry(entry);
                    self
                }
                #[inline]
                pub fn entries<D: fmt::Debug, I: IntoIterator<Item = D>>(
                    &mut self,
                    entries: I,
                ) -> &mut Self {
                    for entry in entries {
                        self.inner.entry(&entry);
                    }
                    self
                }
                #[inline]
                pub fn finish_non_exhaustive(&mut self) -> fmt::Result {
                    if self.inner.has_fields && self.inner.fmt.alternate() {
                        if self.inner.result.is_ok() {
                            self.inner.fmt.deeper().write_literal(b"..\n");
                        }
                        return self.finish();
                    }
                    self.inner.close(if self.inner.has_fields {
                        concat!(", ..", $close)
                    } else {
                        concat!("..", $close)
                    })
                }
                #[inline]
                pub fn finish(&mut self) -> fmt::Result {
                    self.inner.close($close)
                }
            }
        )*};
    }
    sequence_builders! {
        DebugList debug_list "[" "]"
        DebugSet debug_set "{" "}"
    }
    /// Stands for core's `DebugMap`, which has the brackets of a set.
    pub struct DebugMap<'a, 'b> {
        set: DebugSet<'a, 'b>,
        has_key: bool,
    }
    impl DebugMap<'_, '_> {
        #[inline]
        pub fn entry<K: fmt::Debug + ?Sized, V: fmt::Debug + ?Sized>(
            &mut self,
            key: &K,
            value: &V,
        ) -> &mut Self {
            self.key(key).value(value)
        }
        #[inline]
        pub fn key<K: fmt::Debug + ?Sized>(&mut self, key: &K) -> &mut Self {
            if self.set.inner.result.is_ok() {
                assert!(
                    !self.has_key,
                    "attempted to begin a new map entry without completing the previous one"
                );
                self.set.inner.result = self.write_key(key);
            }
            self
        }
        #[inline]
        fn write_key<K: fmt::Debug + ?Sized>(&mut self, key: &K) -> fmt::Result {
            let inner = &mut self.set.inner;
            if inner.fmt.alternate() {
                if !inner.has_fields {
                    inner.fmt.write_literal(b"\n");
                }
                let mut f = inner.fmt.deeper();
                debug_value(key, &mut f)?;
                f.write_literal(b": ");
            } else {
                if inner.has_fields {
                    inner.fmt.write_literal(b", ");
                }
                debug_value(key, inner.fmt)?;
                inner.fmt.write_literal(b": ");
            }
            self.has_key = true;
            Ok(())
        }
        #[inline]
        pub fn value<V: fmt::Debug + ?Sized>(&mut self, value: &V) -> &mut Self {
            if self.set.inner.result.is_ok() {
                assert!(
                    self.has_key,
                    "attempted to format a map value before its key"
                );
                self.set.inner.result = self.write_value(value);
            }
            self.set.inner.has_fields = true;
            self
        }
        #[inline]
        fn write_value<V: fmt::Debug + ?Sized>(&mut self, value: &V) -> fmt::Result {
            let inner = &mut self.set.inner;
            if inner.fmt.alternate() {
                let mut f = inner.fmt.deeper();
                // The key has been written to the same `PadAdapter`: no first indent.
                f.start = 0;
                debug_value(value, &mut f)?;
                f.write_literal(b",\n");
            } else {
                debug_value(value, inner.fmt)?;
            }
            self.has_key = false;
            Ok(())
        }
        #[inline]
        pub fn entries<K: fmt::Debug, V: fmt::Debug, I: IntoIterator<Item = (K, V)>>(
            &mut self,
            entries: I,
        ) -> &mut Self {
            for (key, value) in entries {
                self.entry(&key, &value);
            }
            self
        }
        #[inline]
        fn check_complete(&self) {
            if self.set.inner.result.is_ok() {
                assert!(
                    !self.has_key,
                    "attempted to finish a map with a partial entry"
                );
            }
        }
        #[inline]
        pub fn finish_non_exhaustive(&mut self) -> fmt::Result {
            self.check_complete();
            self.set.finish_non_exhaustive()
        }
        #[inline]
        pub fn finish(&mut self) -> fmt::Result {
            self.check_complete();
            self.set.finish()
        }
    }
    impl<'b> Formatter<'b> {
        #[inline]
        pub fn debug_map<'a>(&'a mut self) -> DebugMap<'a, 'b> {
            DebugMap {
                set: self.debug_set(),
                has_key: false,
            }
        }
        #[inline]
        pub fn debug_struct<'a>(&'a mut self, name: &str) -> DebugStruct<'a, 'b> {
            self.write_literal(name.as_bytes());
            DebugStruct {
                fmt: self,
                result: Ok(()),
                has_fields: false,
            }
        }
        #[inline]
        pub fn debug_tuple<'a>(&'a mut self, name: &str) -> DebugTuple<'a, 'b> {
            self.write_literal(name.as_bytes());
            DebugTuple {
                fmt: self,
                result: Ok(()),
                fields: 0,
                empty_name: name.is_empty(),
            }
        }
    }
    #[inline]
    #[allow(unsafe_code)]
    fn debug_value<T: fmt::Debug + ?Sized>(value: &T, f: &mut Formatter<'_>) -> fmt::Result {
        value.fmt(unsafe { standard(f) })
    }
    impl DebugStruct<'_, '_> {
        #[inline]
        pub fn field<T: fmt::Debug + ?Sized>(&mut self, name: &str, value: &T) -> &mut Self {
            if self.result.is_ok() {
                self.result = self.write_field(name, value);
            }
            self.has_fields = true;
            self
        }
        /// The field with the name `names[i]`.
        #[inline]
        pub fn nth_field<T: fmt::Debug + ?Sized>(
            &mut self,
            names: &[&str],
            i: usize,
            value: &T,
        ) -> &mut Self {
            self.field(names[i], value)
        }
        #[inline]
        fn write_field<T: fmt::Debug + ?Sized>(&mut self, name: &str, value: &T) -> fmt::Result {
            if self.fmt.alternate() {
                if !self.has_fields {
                    self.fmt.write_literal(b" {\n");
                }
                let mut f = self.fmt.deeper();
                f.write_literal(name.as_bytes());
                f.write_literal(b": ");
                debug_value(value, &mut f)?;
                f.write_literal(b",\n");
                return Ok(());
            }
            if self.has_fields {
                self.fmt.write_literal(b", ");
            } else {
                self.fmt.write_literal(b" { ");
            }
            self.fmt.write_literal(name.as_bytes());
            self.fmt.write_literal(b": ");
            debug_value(value, self.fmt)
        }
        #[inline]
        pub fn finish_non_exhaustive(&mut self) -> fmt::Result {
            if self.result.is_ok() {
                if !self.has_fields {
                    self.fmt.write_literal(b" { .. }");
                } else if self.fmt.alternate() {
                    self.fmt.deeper().write_literal(b"..\n");
                    self.fmt.write_literal(b"}");
                } else {
                    self.fmt.write_literal(b", .. }");
                }
            }
            self.result
        }
        #[inline]
        pub fn finish(&mut self) -> fmt::Result {
            if self.has_fields && self.result.is_ok() {
                if self.fmt.alternate() {
                    self.fmt.write_literal(b"}");
                } else {
                    self.fmt.write_literal(b" }");
                }
            }
            self.result
        }
    }
    impl DebugTuple<'_, '_> {
        #[inline]
        pub fn field<T: fmt::Debug + ?Sized>(&mut self, value: &T) -> &mut Self {
            if self.result.is_ok() {
                self.result = self.write_field(value);
            }
            self.fields += 1;
            self
        }
        #[inline]
        fn write_field<T: fmt::Debug + ?Sized>(&mut self, value: &T) -> fmt::Result {
            if self.fmt.alternate() {
                if self.fields == 0 {
                    self.fmt.write_literal(b"(\n");
                }
                let mut f = self.fmt.deeper();
                debug_value(value, &mut f)?;
                f.write_literal(b",\n");
                return Ok(());
            }
            if self.fields == 0 {
                self.fmt.write_literal(b"(");
            } else {
                self.fmt.write_literal(b", ");
            }
            debug_value(value, self.fmt)
        }
        #[inline]
        pub fn finish_non_exhaustive(&mut self) -> fmt::Result {
            if self.result.is_ok() {
                if self.fields == 0 {
                    self.fmt.write_literal(b"(..)");
                } else if self.fmt.alternate() {
                    self.fmt.deeper().write_literal(b"..\n");
                    self.fmt.write_literal(b")");
                } else {
                    self.fmt.write_literal(b", ..)");
                }
            }
            self.result
        }
        #[inline]
        pub fn finish(&mut self) -> fmt::Result {
            if self.fields > 0 && self.result.is_ok() {
                if self.fields == 1 && self.empty_name && !self.fmt.alternate() {
                    self.fmt.write_literal(b",");
                }
                self.fmt.write_literal(b")");
            }
            self.result
        }
    }
    /// Stands for the `fmt::Arguments` of a literal behind a `&dyn Debug`. As in core, the
    /// options of the placeholder do not apply to its text.
    pub struct Literal<'a>(pub &'a str);
    impl fmt::Debug for Literal<'_> {
        #[inline]
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }
    /// The impl in core of a formatting trait for a type with an impl of `Append`.
    #[inline]
    pub fn forward<T: Append + ?Sized, const STYLE: u8>(
        value: &T,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        let (flags, width, precision) = (f.flags, f.width, f.precision);
        value.append(f, STYLE, flags, width, precision);
        Ok(())
    }
    // SAFETY: never run. In the lowered program both are the same type.
    #[inline]
    #[allow(unsafe_code)]
    unsafe fn standard<'a, 'b>(f: *mut Formatter<'b>) -> &'a mut fmt::Formatter<'b> {
        unsafe { &mut *f.cast() }
    }
    // Calls of an impl in the crate under verification or in a library.
    macro_rules! impl_calls {
        ($($name:ident $format:ident)*) => {$(
            #[inline]
            #[allow(unsafe_code)]
            pub fn $name<T: fmt::$format + ?Sized, O: Sink>(
                value: &T,
                out: &mut O,
                flags: u32,
                width: u16,
                precision: u16,
            ) -> fmt::Result {
                let mut f = out.formatter(flags, width, precision);
                value.fmt(unsafe { standard(&mut f) })
            }
        )*};
    }
    impl_calls! {
        display Display
        debug Debug
        lower_hex LowerHex
        upper_hex UpperHex
        octal Octal
        binary Binary
    }
    /// The end of a `format!` that called an impl of the crate.
    #[inline]
    #[allow(unsafe_code)]
    pub fn finish(bytes: Vec<u8>, result: fmt::Result) -> String {
        if result.is_err() {
            panic!(
                "a formatting trait implementation returned an error when the underlying \
                 stream did not: Error"
            );
        }
        // SAFETY: the pieces are UTF-8.
        unsafe { String::from_utf8_unchecked(bytes) }
    }
    /// core's `Argument::from_usize`, for a width or precision given by an argument.
    #[inline]
    pub fn count(count: &usize) -> u16 {
        if *count > usize::from(u16::MAX) {
            panic!("Formatting argument out of range");
        }
        *count as u16
    }
    /// The end of a `print!`, whose output is not modelled.
    #[inline]
    pub fn printed(_: Vec<u8>, result: fmt::Result) {
        if result.is_err() {
            panic!(
                "a formatting trait implementation returned an error when the underlying \
                 stream did not"
            );
        }
    }
    /// alloc's `to_string` of an integer or `bool`, which does not use the `Display` impl.
    #[inline]
    pub fn specialized_to_string<T: Specialized>(value: &T) -> String {
        let mut text = Text {
            room: vec![0; T::MOST],
            len: 0,
            capacity: 0,
        };
        value.append(&mut text, b'd', PLAIN, 0, 0);
        text.capacity = value.capacity(text.len);
        string(text)
    }
    /// alloc's `ToString::to_string` of a type with an impl of `Display` in the crate.
    #[inline]
    #[allow(unsafe_code)]
    pub fn to_string<T: fmt::Display + ?Sized>(value: &T) -> String {
        let mut bytes = Vec::new();
        if display(value, &mut bytes, PLAIN, 0, 0).is_err() {
            panic!("a Display implementation returned an error unexpectedly: Error");
        }
        // SAFETY: the pieces are UTF-8.
        unsafe { String::from_utf8_unchecked(bytes) }
    }
}

/// `std::collections::HashMap`, to which the driver redirects std's types and
/// methods by name. Type parameters are matched by name too. Entries are found
/// by `==` alone, so the driver admits only keys whose `Hash` agrees with it, and
/// only hashers that give equal keys the same hash.
pub mod collections {
    use crate::tables::{fixed::*, random::*};
    include!("collections.rs");
}
pub mod moving_collections {
    use crate::tables::{moving::*, random::*};
    include!("collections.rs");
}
pub mod hashed_collections {
    use crate::tables::{fixed::*, hashed::*};
    include!("collections.rs");
}
pub mod moving_hashed_collections {
    use crate::tables::{hashed::*, moving::*};
    include!("collections.rs");
}
/// How the modules above differ.
mod tables {
    pub mod fixed {
        pub type Place<T> = T;
        pub fn place<T>(slot: T) -> Place<T> {
            slot
        }
        pub const ENTRIES_MOVE: bool = false;
    }
    /// If the crate has `unsafe` code or raw pointers, it could observe that the table
    /// moves its entries when it grows, or stores one where another was removed. Here
    /// each entry has a box of its own. Its nodes do not move, so that symex knows
    /// their number. That box makes Z3 much slower, so the other crates do not have it.
    pub mod moving {
        pub type Place<T> = Box<T>;
        pub fn place<T>(slot: T) -> Place<T> {
            Box::new(slot)
        }
        pub const ENTRIES_MOVE: bool = true;
    }
    /// For crates whose maps all have std's `RandomState`.
    pub mod random {
        pub type Order = Vec<usize>;
        pub type State<S> = std::marker::PhantomData<S>;
        // Not functions, as each call makes Z3 slower.
        macro_rules! stored {
            ($order:expr) => {
                $order
            };
        }
        macro_rules! state {
            () => {
                PhantomData
            };
        }
        pub(crate) use {state, stored};
        pub const HASHES: bool = false;
    }
    /// For crates that name another hasher, which runs wherever std's map runs it, as
    /// it may panic. A map is as large as std's for each hasher, which leaves only a
    /// pointer for its order.
    pub mod hashed {
        pub type Order = Box<Vec<usize>>;
        pub type State<S> = std::mem::MaybeUninit<S>;
        macro_rules! stored {
            ($order:expr) => {
                Box::new($order)
            };
        }
        macro_rules! state {
            () => {
                State::uninit()
            };
        }
        pub(crate) use {state, stored};
        pub const HASHES: bool = true;
    }
}

#[allow(unsafe_code)]
pub mod locks {
    use std::pin::Pin;

    /// macOS's `OnceBox::get_or_init` for the `pthread_mutex_t` of a `Mutex`, all
    /// zeros while it is unlocked.
    pub fn get_or_init<T>(once: &mut *mut T) -> Pin<&'static T> {
        if once.is_null() {
            *once = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        }
        unsafe { Pin::new_unchecked(&**once) }
    }

    /// The destructor of macOS's `Mutex`, which leaks a locked one.
    pub fn drop<T>(once: &mut *mut T) {
        let mutex = std::mem::replace(once, std::ptr::null_mut());
        if let Some(0) = unsafe { (mutex as *const i64).as_ref() } {
            std::mem::drop(unsafe { Box::from_raw(mutex) });
        }
    }
}

/// `call` and `wait` of the futex `Once`, for which rustc exports no MIR. Without
/// threads only the closure that is running can find the `Once` running, and then
/// neither returns. A panic does not unwind, so no `Once` is ever poisoned.
pub mod once {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::OnceState;

    const RUNNING: u32 = 1;
    const COMPLETE: u32 = 0;

    #[allow(unsafe_code)]
    #[inline]
    pub fn call(state: &AtomicU32, f: &mut dyn FnMut(&OnceState)) {
        match state.load(Ordering::Acquire) {
            COMPLETE => {}
            RUNNING => panic!("deadlock: Once initialized again by its own closure"),
            _ => {
                state.store(RUNNING, Ordering::Relaxed);
                // SAFETY: all zeros is `poisoned: false` and the state `COMPLETE`.
                f(&unsafe { std::mem::zeroed() });
                state.store(COMPLETE, Ordering::Release);
            }
        }
    }
    #[inline]
    pub fn wait(state: &AtomicU32) {
        if state.load(Ordering::Acquire) != COMPLETE {
            panic!("deadlock: waiting for a Once that no other thread completes");
        }
    }
}

/// alloc's bodies of `String::from_utf16` and its byte-order forms, for which
/// rustc exports no MIR. Only `error` differs: alloc builds it from a private
/// field.
pub mod utf16 {
    use std::string::FromUtf16Error;

    // `FromUtf16Error(())`. The driver gives the body.
    pub fn error() -> FromUtf16Error {
        unreachable!()
    }
    #[inline]
    pub fn from_utf16(v: &[u16]) -> Result<String, FromUtf16Error> {
        let mut ret = String::with_capacity(v.len());
        for c in char::decode_utf16(v.iter().cloned()) {
            let Ok(c) = c else {
                return Err(error());
            };
            ret.push(c);
        }
        Ok(ret)
    }
    macro_rules! byte_order {
        ($strict:ident, $lossy:ident, $endian:literal, $decode:path) => {
            #[inline]
            #[allow(unsafe_code)]
            pub fn $strict(v: &[u8]) -> Result<String, FromUtf16Error> {
                let (chunks, []) = v.as_chunks::<2>() else {
                    return Err(error());
                };
                // SAFETY: any two bytes are a valid `u16`.
                match (cfg!(target_endian = $endian), unsafe {
                    v.align_to::<u16>()
                }) {
                    (true, ([], v, [])) => String::from_utf16(v),
                    _ => char::decode_utf16(chunks.iter().copied().map($decode))
                        .collect::<Result<_, _>>()
                        .map_err(|_| error()),
                }
            }
            #[inline]
            #[allow(unsafe_code)]
            pub fn $lossy(v: &[u8]) -> String {
                // SAFETY: any two bytes are a valid `u16`.
                match (cfg!(target_endian = $endian), unsafe {
                    v.align_to::<u16>()
                }) {
                    (true, ([], v, [])) => String::from_utf16_lossy(v),
                    (true, ([], v, [_remainder])) => String::from_utf16_lossy(v) + "\u{FFFD}",
                    _ => {
                        let (chunks, remainder) = v.as_chunks::<2>();
                        let string: String =
                            char::decode_utf16(chunks.iter().copied().map($decode))
                                .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
                                .collect();
                        if remainder.is_empty() {
                            string
                        } else {
                            string + "\u{FFFD}"
                        }
                    }
                }
            }
        };
    }
    byte_order!(
        from_utf16le,
        from_utf16le_lossy,
        "little",
        u16::from_le_bytes
    );
    byte_order!(from_utf16be, from_utf16be_lossy, "big", u16::from_be_bytes);
}

/// alloc's bodies of `+=` of a `Cow<str>` and of `String::from(cow)`, for which rustc
/// exports no MIR.
pub mod cow {
    use std::borrow::Cow;

    #[inline]
    fn append(cow: &mut Cow<'_, str>, text: &str) {
        if let Cow::Borrowed(lhs) = *cow {
            let mut s = String::with_capacity(lhs.len() + text.len());
            s.push_str(lhs);
            *cow = Cow::Owned(s);
        }
        cow.to_mut().push_str(text);
    }
    #[inline]
    pub fn add_text<'a>(cow: &mut Cow<'a, str>, rhs: &'a str) {
        if cow.is_empty() {
            *cow = Cow::Borrowed(rhs)
        } else if !rhs.is_empty() {
            append(cow, rhs)
        }
    }
    #[inline]
    pub fn add_cow<'a>(cow: &mut Cow<'a, str>, rhs: Cow<'a, str>) {
        if cow.is_empty() {
            *cow = rhs
        } else if !rhs.is_empty() {
            append(cow, &rhs)
        }
    }
    #[inline]
    pub fn into_string(cow: Cow<'_, str>) -> String {
        cow.into_owned()
    }
}

/// core's and alloc's `Display` impls of errors, for which rustc exports no MIR.
pub mod errors {
    use std::fmt::{Display, Formatter, Result};
    use std::num::IntErrorKind;

    macro_rules! fixed_texts {
        ($($name:ident $error:ty, $text:literal;)*) => {$(
            #[inline]
            pub fn $name(_: &$error, f: &mut Formatter<'_>) -> Result {
                Display::fmt($text, f)
            }
        )*};
    }
    fixed_texts! {
        borrow std::cell::BorrowError, "RefCell already mutably borrowed";
        borrow_mut std::cell::BorrowMutError, "RefCell already borrowed";
        char_try_from std::char::CharTryFromError, "converted integer out of range for `char`";
        format std::fmt::Error, "an error occurred when formatting an argument";
        from_utf16 std::string::FromUtf16Error, "invalid utf-16: lone surrogate found";
        parse_bool std::str::ParseBoolError, "provided string was not `true` or `false`";
        try_from_int std::num::TryFromIntError, "out of range integral type conversion attempted";
    }
    // One call for each text, whose length symex then knows.
    #[inline]
    pub fn parse_int(error: &std::num::ParseIntError, f: &mut Formatter<'_>) -> Result {
        match error.kind() {
            IntErrorKind::Empty => Display::fmt("cannot parse integer from empty string", f),
            IntErrorKind::InvalidDigit => Display::fmt("invalid digit found in string", f),
            IntErrorKind::PosOverflow => Display::fmt("number too large to fit in target type", f),
            IntErrorKind::NegOverflow => Display::fmt("number too small to fit in target type", f),
            IntErrorKind::Zero => Display::fmt("number would be zero for non-zero type", f),
            // `NotAPowerOfTwo`, the only other kind, is unstable.
            _ => Display::fmt("number is not a power of two", f),
        }
    }
    #[inline]
    pub fn utf8(error: &std::str::Utf8Error, f: &mut Formatter<'_>) -> Result {
        let index = error.valid_up_to();
        match error.error_len() {
            Some(len) => {
                write!(
                    f,
                    "invalid utf-8 sequence of {len} bytes from index {index}"
                )
            }
            None => write!(f, "incomplete utf-8 byte sequence from index {index}"),
        }
    }
}

/// alloc's `rc_inner_layout_for_value_layout` and `arcinner_layout_for_value_layout`,
/// for which rustc exports no MIR: two counts, then the value.
pub mod counted {
    use std::alloc::Layout;

    #[inline]
    pub fn layout(value: Layout) -> Layout {
        let counts = Layout::new::<[usize; 2]>();
        counts.extend(value).unwrap().0.pad_to_align()
    }
}

/// core's `ptr_rotate` for elements that are not integers: the same permutation, in place.
pub mod rotation {
    use std::ptr;

    /// Reverses the `n` elements at `first`. For a symbolic distance `n` is symbolic too, so
    /// the loop is bounded by the length of the whole slice, which symex can often fold.
    ///
    /// `BYTES` also moves the padding of an element, which only `unsafe` code can observe.
    /// Those copies through a `MaybeUninit` cost the solver much more.
    ///
    /// # Safety
    /// The `n` elements must be valid for reads and writes, and `n <= len`.
    #[allow(unsafe_code)]
    #[inline]
    unsafe fn reverse<T, const BYTES: bool>(first: *mut T, n: usize, len: usize) {
        let mut i = 0;
        while i < len / 2 {
            if i < n / 2 {
                // SAFETY: both offsets are below `n`, and each element is written once
                // for each time it is read.
                unsafe {
                    let (a, b) = (first.add(i), first.add(n - 1 - i));
                    if BYTES {
                        ptr::swap(a, b);
                    } else {
                        let element = ptr::read(a);
                        ptr::write(a, ptr::read(b));
                        ptr::write(b, element);
                    }
                }
            }
            i += 1;
        }
    }
    /// # Safety
    /// As for `ptr_rotate`: the `left` elements before `mid` and the `right` ones from it
    /// must be valid for reads and writes.
    #[allow(unsafe_code)]
    #[inline]
    pub unsafe fn rotate<T, const BYTES: bool>(left: usize, mid: *mut T, right: usize) {
        if size_of::<T>() == 0 || left == 0 || right == 0 {
            return;
        }
        let len = left + right;
        // SAFETY: the parts are the caller's.
        unsafe {
            let first = mid.sub(left);
            reverse::<T, BYTES>(first, left, len);
            reverse::<T, BYTES>(mid, right, len);
            reverse::<T, BYTES>(first, len, len);
        }
    }
}

/// core's `raw_eq` of two arrays, element by element: core compares only arrays whose
/// elements are equal exactly when their bytes are. It reads all bytes, which must be
/// initialised, so the loop does not stop at the first difference.
pub mod equality {
    #[inline]
    pub fn arrays<T: PartialEq, const N: usize>(a: &[T; N], b: &[T; N]) -> bool {
        let mut equal = true;
        let mut i = 0;
        while i < N {
            equal &= a[i] == b[i];
            i += 1;
        }
        equal
    }
}

/// `String::try_reserve`, for which rustc exports no MIR.
pub mod strings {
    use std::collections::TryReserveError;

    #[inline]
    #[allow(unsafe_code)]
    pub fn try_reserve(text: &mut String, additional: usize) -> Result<(), TryReserveError> {
        // SAFETY: the bytes stay as they are.
        unsafe { text.as_mut_vec() }.try_reserve(additional)
    }
}

/// alloc's `clone` and `default` of a `Box<str>`, for which rustc exports no MIR.
pub mod boxed_str {
    #[inline]
    pub fn clone(text: &Box<str>) -> Box<str> {
        Box::from(&**text)
    }
    #[inline]
    pub fn default() -> Box<str> {
        Box::from("")
    }
}

/// `exit` and `abort` as function values, for which rustc exports no MIR. The driver
/// lowers the calls.
pub mod process {
    #[inline]
    pub fn exit(code: i32) -> ! {
        std::process::exit(code)
    }
    #[inline]
    pub fn abort() -> ! {
        std::process::abort()
    }
}
