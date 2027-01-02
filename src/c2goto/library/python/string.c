#include <ctype.h>
#include <limits.h>
#include <stddef.h>
#include <string.h>
#include "python_types.h"

// Python character isalpha - handles ASCII letters only in a single-byte
// context.
_Bool __python_char_isalpha(int c)
{
__ESBMC_HIDE:;
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// A deterministic str hash: equal strings hash equal, as hash() requires.
// FNV-1a, shifted so the result is never negative, and so never -1.
long __python_str_hash(const char *s)
{
__ESBMC_HIDE:;
  unsigned long h = 14695981039346656037UL;
  while (*s)
  {
    h ^= (unsigned char)*s++;
    h *= 1099511628211UL;
  }
  return (long)(h >> 3);
}

size_t __python_strnlen_bounded(const char *s, size_t max_len)
{
__ESBMC_HIDE:;
  size_t i = 0;
  while (i < max_len)
  {
    if (s[i] == '\0')
      return i;
    i++;
  }

  __ESBMC_assert(0, "string not null-terminated");
  return max_len;
}

// len() of a str: the scan stops at the end of the object holding it, so a
// str whose NUL position is symbolic, such as str(n) for a symbolic n, has a
// bounded scan when its object size is concrete (#10395). With no NUL in the
// object the read past it fails the check strlen's read would, and the path
// ends there instead of scanning on.
size_t __python_str_len(const char *s)
{
__ESBMC_HIDE:;
  size_t room = __ESBMC_get_object_size(s) - (size_t)__ESBMC_POINTER_OFFSET(s);
  for (size_t i = 0; i < room; ++i)
    if (s[i] == '\0')
      return i;
  char past = s[room];
  (void)past;
  __ESBMC_assume(0);
  return room;
}

// strcmp for str comparisons, with the scan stopped at the end of the smaller
// object as __python_str_len's is, so comparing two strs whose NUL positions
// are symbolic, such as a slice of str(n) and str(n), ends when one's object
// has a concrete size (#10395). The rooms are read before any branch, which
// keeps them concrete.
int __python_str_cmp(const char *a, const char *b)
{
__ESBMC_HIDE:;
  const size_t room_a =
    __ESBMC_get_object_size(a) - (size_t)__ESBMC_POINTER_OFFSET(a);
  const size_t room_b =
    __ESBMC_get_object_size(b) - (size_t)__ESBMC_POINTER_OFFSET(b);
  const unsigned char *s1 = (const unsigned char *)a;
  const unsigned char *s2 = (const unsigned char *)b;
  size_t i = 0;
  unsigned char c1, c2;
  // strcmp's loop, whose exit symex already folds when one side's NUL is
  // concrete.
  do
  {
    if (i >= room_a || i >= room_b)
    {
      char past = i >= room_a ? a[i] : b[i];
      (void)past;
      __ESBMC_assume(0);
    }
    c1 = s1[i];
    c2 = s2[i];
    ++i;
    if (c1 == '\0')
      return c1 - c2;
  } while (c1 == c2);
  return c1 - c2;
}

// Whether the UTF-8 character at `s` is a letter from U+00C0 to U+027F. Python
// classifies by code point, so any other character beyond ASCII is left open
// by the predicates below (#13737).
static _Bool __python_is_latin_letter(const char *s)
{
__ESBMC_HIDE:;
  unsigned char c = (unsigned char)*s;
  if (c < 0xC3 || c > 0xC9)
    return 0;
  unsigned char next = (unsigned char)s[1];
  // The multiplication and division signs are U+00D7 and U+00F7.
  return (next & 0xC0) == 0x80 && !(c == 0xC3 && (next & 0xDF) == 0x97);
}

// Python string isalpha - exact for ASCII and the Latin letters.
_Bool __python_str_isalpha(const char *s)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  while (*s)
  {
    unsigned char c = (unsigned char)*s;

    if (c >= 0x80)
    {
      if (!__python_is_latin_letter(s))
        return nondet_bool();
      s++;
    }
    else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')))
      return 0;
    s++;
  }

  return 1;
}

static void __python_str_normalize_range(int *start, int *end, size_t len_s)
{
__ESBMC_HIDE:;
  int len_i = (int)len_s;

  if (*start == INT_MIN)
    *start = 0;

  if (*end == INT_MIN)
    *end = len_i;

  if (*start < 0)
    *start = *start + len_i;
  if (*end < 0)
    *end = *end + len_i;

  // start is not clamped to the length, as in CPython: past it, nothing is
  // found, not even ''.
  if (*start < 0)
    *start = 0;

  if (*end < 0)
    *end = 0;
  if (*end > len_i)
    *end = len_i;

  // Do not force end >= start; Python allows empty ranges when start > end.
}

// Python character isdigit - checks if a single character is a digit
_Bool __python_char_isdigit(int c)
{
__ESBMC_HIDE:;
  return (c >= '0' && c <= '9');
}

_Bool __python_str_isdigit(const char *s)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  while (*s)
  {
    if ((unsigned char)*s >= 0x80 && !__python_is_latin_letter(s))
      return nondet_bool();
    if (!isdigit((unsigned char)*s))
      return 0;
    s++;
  }
  return 1;
}

// Python string isascii - true iff every byte is below 0x80. A UTF-8 byte at
// or above 0x80 belongs to a non-ASCII code point, so this matches CPython's
// per-code-point check. True on the empty string.
_Bool __python_str_isascii(const char *s)
{
__ESBMC_HIDE:;
  while (*s)
  {
    if ((unsigned char)*s >= 0x80)
      return 0;
    s++;
  }
  return 1;
}

// Python len() of a str - its code points, which are the UTF-8 bytes that are
// not continuation bytes (0b10xxxxxx).
size_t __python_str_codepoint_len(const char *s)
{
__ESBMC_HIDE:;
  size_t len = 0;
  while (*s)
  {
    if (((unsigned char)*s & 0xC0) != 0x80)
      len++;
    s++;
  }
  return len;
}

// Python string isalnum - true iff the string is non-empty and every
// character is a letter or a digit. Exact for ASCII and the Latin letters.
_Bool __python_str_isalnum(const char *s)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  while (*s)
  {
    unsigned char c = (unsigned char)*s;
    if (c >= 0x80)
    {
      if (!__python_is_latin_letter(s))
        return nondet_bool();
      s++;
    }
    else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9')))
      return 0;
    s++;
  }
  return 1;
}

// Whether c is whitespace: for a str method (str_ws) the C set and \x1c-\x1f,
// for a bytes method the C set only.
static _Bool __python_is_ws(unsigned char c, _Bool str_ws)
{
__ESBMC_HIDE:;
  return c == ' ' || (c >= '\t' && c <= '\r') ||
         (str_ws && c >= 0x1c && c <= 0x1f);
}

// Whether the character at u, three bytes of UTF-8, is whitespace to a str.
static _Bool __python_is_wide_ws(const unsigned char *u)
{
__ESBMC_HIDE:;
  if ((u[0] & 0xf0) != 0xe0 || !u[1] || !u[2])
    return 0;
  unsigned c = (u[0] & 0xfu) << 12 | (u[1] & 0x3fu) << 6 | (u[2] & 0x3fu);
  return (c >= 0x2000 && c <= 0x200a) || c == 0x1680 || c == 0x2028 ||
         c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

// The length in bytes of the whitespace character that starts at s, or 0 when
// none does. A str method (str_ws) also takes the non-ASCII ones.
static size_t __python_ws_len(const char *s, _Bool str_ws)
{
__ESBMC_HIDE:;
  const unsigned char *u = (const unsigned char *)s;
  if (__python_is_ws(u[0], str_ws))
    return 1;
  if (!str_ws || u[0] < 0x80)
    return 0;
  if (u[0] == 0xc2 && (u[1] == 0x85 || u[1] == 0xa0))
    return 2;
  return __python_is_wide_ws(u) ? 3 : 0;
}

static _Bool __python_isspace_impl(const char *s, _Bool str_ws)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  while (*s)
  {
    size_t length = __python_ws_len(s, str_ws);
    if (!length)
      return 0;
    s += length;
  }

  return 1;
}

// Python string isspace: checks if all characters are whitespace
_Bool __python_str_isspace(const char *s)
{
__ESBMC_HIDE:;
  return __python_isspace_impl(s, 1);
}

_Bool __python_bytes_isspace(const char *s)
{
__ESBMC_HIDE:;
  return __python_isspace_impl(s, 0);
}

static const char *__python_lstrip_impl(const char *s, _Bool str_ws)
{
__ESBMC_HIDE:;
  if (!s)
    return s;

  while (*s)
  {
    size_t length = __python_ws_len(s, str_ws);
    if (!length)
      break;
    s += length;
  }

  return s;
}

static const char *__python_rstrip_impl(const char *s, _Bool str_ws)
{
__ESBMC_HIDE:;
  if (!s)
    return s;

  const char *start = s;
  const char *end = start;

  while (*end)
  {
    end++;
  }

  while (end > start)
  {
    // A continuation byte belongs to the character that starts before it.
    const char *last = end - 1;
    while (last > start && ((unsigned char)*last & 0xc0) == 0x80)
      last--;
    if (last + __python_ws_len(last, str_ws) != end)
      break;
    end = last;
  }

  size_t len = (size_t)(end - start);
  char *buffer = __ESBMC_alloca(len + 1);

  size_t i = 0;
  while (i < len)
  {
    buffer[i] = start[i];
    ++i;
  }

  buffer[len] = '\0';

  return buffer;
}

// Python string lstrip: removes leading whitespace characters
const char *__python_str_lstrip(const char *s)
{
__ESBMC_HIDE:;
  return __python_lstrip_impl(s, 1);
}

const char *__python_bytes_lstrip(const char *s)
{
__ESBMC_HIDE:;
  return __python_lstrip_impl(s, 0);
}

// Python string rstrip: removes trailing whitespace characters
const char *__python_str_rstrip(const char *s)
{
__ESBMC_HIDE:;
  return __python_rstrip_impl(s, 1);
}

const char *__python_bytes_rstrip(const char *s)
{
__ESBMC_HIDE:;
  return __python_rstrip_impl(s, 0);
}

// Python string strip: removes leading and trailing whitespace characters
const char *__python_str_strip(const char *s)
{
__ESBMC_HIDE:;
  return __python_rstrip_impl(__python_lstrip_impl(s, 1), 1);
}

const char *__python_bytes_strip(const char *s)
{
__ESBMC_HIDE:;
  return __python_rstrip_impl(__python_lstrip_impl(s, 0), 0);
}

// Python string strip with custom chars - removes chars from both ends
const char *__python_str_strip_chars(const char *s, const char *chars)
{
__ESBMC_HIDE:;
  if (!s)
    return s;
  if (!chars || !*chars)
    return __python_str_strip(s);

  // Skip leading chars
  while (*s)
  {
    _Bool found = 0;
    const char *p = chars;
    while (*p && !found)
    {
      if (*p == *s)
        found = 1;
      p++;
    }
    if (!found)
      break;
    s++;
  }

  const char *start = s;
  const char *end = start;

  // Find the end
  while (*end)
  {
    end++;
  }

  // Skip trailing chars
  while (end > start)
  {
    _Bool found = 0;
    const char *p = chars;
    char ch = *(end - 1);
    while (*p && !found)
    {
      if (*p == ch)
        found = 1;
      p++;
    }
    if (!found)
      break;
    end--;
  }

  size_t len = (size_t)(end - start);
  char *buffer = __ESBMC_alloca(len + 1);

  size_t i = 0;
  while (i < len)
  {
    buffer[i] = start[i];
    ++i;
  }

  buffer[len] = '\0';

  return buffer;
}

// Python string lstrip with custom chars - removes chars from left
const char *__python_str_lstrip_chars(const char *s, const char *chars)
{
__ESBMC_HIDE:;
  if (!s)
    return s;
  if (!chars || !*chars)
    return __python_str_lstrip(s);

  // Skip leading chars; return pointer into original string (no copy needed)
  while (*s)
  {
    _Bool found = 0;
    const char *p = chars;
    while (*p && !found)
    {
      if (*p == *s)
        found = 1;
      p++;
    }
    if (!found)
      break;
    s++;
  }

  return s;
}

// Python string rstrip with custom chars - removes chars from right
const char *__python_str_rstrip_chars(const char *s, const char *chars)
{
__ESBMC_HIDE:;
  if (!s)
    return s;
  if (!chars || !*chars)
    return __python_str_rstrip(s);

  const char *start = s;
  const char *end = start;

  // Find the end
  while (*end)
  {
    end++;
  }

  // Skip trailing chars
  while (end > start)
  {
    _Bool found = 0;
    const char *p = chars;
    char ch = *(end - 1);
    while (*p && !found)
    {
      if (*p == ch)
        found = 1;
      p++;
    }
    if (!found)
      break;
    end--;
  }

  size_t len = (size_t)(end - start);
  char *buffer = __ESBMC_alloca(len + 1);

  size_t i = 0;
  while (i < len)
  {
    buffer[i] = start[i];
    ++i;
  }

  buffer[len] = '\0';

  return buffer;
}

// Python character islower - checks if a single character is lowercase
_Bool __python_char_islower(int c)
{
__ESBMC_HIDE:;
  return (c >= 'a' && c <= 'z');
}

// Python string islower - checks if all cased characters are lowercase
_Bool __python_str_islower(const char *s)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  _Bool has_cased = 0;

  while (*s)
  {
    unsigned char c = (unsigned char)*s;

    if (c >= 'A' && c <= 'Z')
      return 0;

    if (c >= 'a' && c <= 'z')
      has_cased = 1;

    if (c >= 0x80)
    {
      // From U+00C0 to U+00FF, a capital's second byte is below 0x9F.
      if (c != 0xC3 || !__python_is_latin_letter(s))
        return nondet_bool();
      if ((unsigned char)s[1] < 0x9F)
        return 0;
      has_cased = 1;
      s++;
    }

    s++;
  }

  return has_cased;
}

// Python string isupper - true iff every cased character is uppercase
// and there is at least one cased character. Mirrors __python_str_islower
// with the cases swapped.
_Bool __python_str_isupper(const char *s)
{
__ESBMC_HIDE:;
  if (!s || !*s)
    return 0;

  _Bool has_cased = 0;

  while (*s)
  {
    unsigned char c = (unsigned char)*s;

    if (c >= 'a' && c <= 'z')
      return 0;

    if (c >= 'A' && c <= 'Z')
      has_cased = 1;

    if (c >= 0x80)
    {
      // From U+00C0 to U+00FF, a capital's second byte is below 0x9F.
      if (c != 0xC3 || !__python_is_latin_letter(s))
        return nondet_bool();
      if ((unsigned char)s[1] >= 0x9F)
        return 0;
      has_cased = 1;
      s++;
    }

    s++;
  }

  return has_cased;
}

// isdecimal, istitle and isprintable on ASCII text. CPython classifies code
// points, so a UTF-8 byte (>= 0x80) makes the answer nondeterministic.
_Bool __python_str_isdecimal(const char *s)
{
__ESBMC_HIDE:;
  if (!*s)
    return 0;
  while (*s)
  {
    unsigned char c = (unsigned char)*s++;
    if (c >= 0x80)
      return nondet_bool();
    if (c < '0' || c > '9')
      return 0;
  }
  return 1;
}

_Bool __python_str_istitle(const char *s)
{
__ESBMC_HIDE:;
  _Bool cased = 0, prev_cased = 0;
  while (*s)
  {
    unsigned char c = (unsigned char)*s++;
    if (c >= 0x80)
      return nondet_bool();
    _Bool upper = c >= 'A' && c <= 'Z';
    _Bool lower = c >= 'a' && c <= 'z';
    if ((upper && prev_cased) || (lower && !prev_cased))
      return 0;
    prev_cased = upper || lower;
    cased = cased || prev_cased;
  }
  return cased;
}

_Bool __python_str_isprintable(const char *s)
{
__ESBMC_HIDE:;
  while (*s)
  {
    unsigned char c = (unsigned char)*s++;
    if (c >= 0x80)
      return nondet_bool();
    if (c < 0x20 || c == 0x7f)
      return 0;
  }
  return 1;
}

// Python character lower - converts a single character to lowercase
int __python_char_lower(int c)
{
__ESBMC_HIDE:;
  if (c >= 'A' && c <= 'Z')
    return c + ('a' - 'A');
  return c;
}

// Python character upper - converts a single character to uppercase
int __python_char_upper(int c)
{
__ESBMC_HIDE:;
  if (c >= 'a' && c <= 'z')
    return c - ('a' - 'A');
  return c;
}

// Case mapping of a 2-byte UTF-8 code point (Latin-1 Supplement, Greek and
// Cyrillic); every mapping keeps the encoding length. A row maps the lowercase
// range [lo, hi] to uppercase by subtracting delta; both is 0 where the
// reverse direction is not a mapping (the sigma, whose lowercase depends on its
// position in the word, and the micro sign, which lowercases to a Greek mu).
// The rows are summed without branches so a symbolic string needs no extra
// unwinding.
#define __PYTHON_CASE_ROWS(ROW)                                                \
  ROW(0xE0, 0xF6, 0x20, 1)                                                     \
  ROW(0xF8, 0xFE, 0x20, 1)                                                     \
  ROW(0xFF, 0xFF, -0x79, 1)                                                    \
  ROW(0xB5, 0xB5, -0x2E7, 0)                                                   \
  ROW(0x3B1, 0x3C1, 0x20, 1)                                                   \
  ROW(0x3C2, 0x3C2, 0x1F, 0)                                                   \
  ROW(0x3C3, 0x3C3, 0x20, 0)                                                   \
  ROW(0x3C4, 0x3CB, 0x20, 1)                                                   \
  ROW(0x3AC, 0x3AC, 0x26, 1)                                                   \
  ROW(0x3AD, 0x3AF, 0x25, 1)                                                   \
  ROW(0x3CC, 0x3CC, 0x40, 1)                                                   \
  ROW(0x3CD, 0x3CE, 0x3F, 1)                                                   \
  ROW(0x430, 0x44F, 0x20, 1)                                                   \
  ROW(0x450, 0x45F, 0x50, 1)

static int __python_cp_case(int cp, _Bool to_upper)
{
__ESBMC_HIDE:;
  int delta = 0;
#define __PYTHON_UPPER_ROW(lo, hi, d, both)                                    \
  delta += (d) * (to_upper & (cp >= (lo)) & (cp <= (hi)));
#define __PYTHON_LOWER_ROW(lo, hi, d, both)                                    \
  delta += (d) * (!to_upper & (both) & (cp >= (lo) - (d)) & (cp <= (hi) - (d)));
  __PYTHON_CASE_ROWS(__PYTHON_UPPER_ROW)
  __PYTHON_CASE_ROWS(__PYTHON_LOWER_ROW)
  return to_upper ? cp - delta : cp + delta;
}

// Python string lower and upper - map every character, bounded to 255 bytes
// of result. A 2-byte sequence is decoded, mapped and re-encoded in place.
static char *__python_str_case(const char *s, _Bool to_upper)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)s;

  char *buffer = __ESBMC_alloca(256);

  int i = 0;
  int j = 0;
  while (j < 254 && s[i])
  {
    unsigned char c = (unsigned char)s[i];
    if (to_upper && c == 0xC3 && (unsigned char)s[i + 1] == 0x9F)
    {
      /* ß -> "SS" */
      buffer[j++] = 'S';
      buffer[j++] = 'S';
      i += 2;
    }
    else if ((c & 0xE0) == 0xC0 && ((unsigned char)s[i + 1] & 0xC0) == 0x80)
    {
      int cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
      cp = __python_cp_case(cp, to_upper);
      buffer[j++] = (char)(0xC0 | (cp >> 6));
      buffer[j++] = (char)(0x80 | (cp & 0x3F));
      i += 2;
    }
    else if (to_upper && c >= 'a' && c <= 'z')
    {
      buffer[j++] = c - ('a' - 'A');
      i++;
    }
    else if (!to_upper && c >= 'A' && c <= 'Z')
    {
      buffer[j++] = c + ('a' - 'A');
      i++;
    }
    else
    {
      buffer[j++] = c;
      i++;
    }
  }

  if (j >= 254 && s[i] != '\0')
    __ESBMC_assert(
      0, "String too long for lower()/upper() - exceeds 255 bytes");

  buffer[j] = '\0';

  return buffer;
}

char *__python_str_lower(const char *s)
{
__ESBMC_HIDE:;
  return __python_str_case(s, 0);
}

char *__python_str_upper(const char *s)
{
__ESBMC_HIDE:;
  return __python_str_case(s, 1);
}

// Python string swapcase - returns a new string with ASCII lowercase
// letters uppercased and uppercase letters lowercased; other bytes
// pass through unchanged. Bounded to 255 chars on the receiver, like
// __python_str_lower / _upper, to keep the symbolic loop tractable;
// longer strings trip an explicit assertion rather than silently
// truncating.
char *__python_str_swapcase(const char *s)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)s;

  char *buffer = __ESBMC_alloca(256);

  size_t i = 0;
  while (i < 255 && s[i])
  {
    char c = s[i];
    if (c >= 'a' && c <= 'z')
      buffer[i] = c - ('a' - 'A');
    else if (c >= 'A' && c <= 'Z')
      buffer[i] = c + ('a' - 'A');
    else
      buffer[i] = c;
    i++;
  }

  if (s[i] != '\0')
  {
    __ESBMC_assert(
      0, "String too long for swapcase() - exceeds 255 characters");
  }

  buffer[i] = '\0';

  return buffer;
}

// Python string capitalize - returns a copy with the first ASCII letter
// uppercased and every subsequent ASCII letter lowercased. Non-letter
// characters pass through unchanged at their positions. Bounded to 255
// chars on the receiver, like the lower/upper/swapcase models; longer
// strings trip an explicit assertion rather than silently truncating.
char *__python_str_capitalize(const char *s)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)s;

  char *buffer = __ESBMC_alloca(256);

  size_t i = 0;
  while (i < 255 && s[i])
  {
    char c = s[i];
    if (i == 0 && c >= 'a' && c <= 'z')
      buffer[i] = c - ('a' - 'A');
    else if (i > 0 && c >= 'A' && c <= 'Z')
      buffer[i] = c + ('a' - 'A');
    else
      buffer[i] = c;
    i++;
  }

  if (s[i] != '\0')
  {
    __ESBMC_assert(
      0, "String too long for capitalize() - exceeds 255 characters");
  }

  buffer[i] = '\0';

  return buffer;
}

// Python string title - returns a copy where the first ASCII letter of
// each word is uppercased and every other letter is lowercased. A word
// starts on any letter that is immediately preceded by a non-letter
// (or by the start of the string); non-letter characters pass through
// unchanged. Bounded to 255 chars on the receiver, same as the
// lower/upper/swapcase/capitalize models.
char *__python_str_title(const char *s)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)s;

  char *buffer = __ESBMC_alloca(256);

  _Bool prev_was_letter = 0;
  size_t i = 0;
  while (i < 255 && s[i])
  {
    char c = s[i];
    _Bool is_lower = (c >= 'a' && c <= 'z');
    _Bool is_upper = (c >= 'A' && c <= 'Z');

    if (is_lower || is_upper)
    {
      if (!prev_was_letter)
        buffer[i] = is_upper ? c : (char)(c - ('a' - 'A'));
      else
        buffer[i] = is_lower ? c : (char)(c + ('a' - 'A'));
      prev_was_letter = 1;
    }
    else
    {
      buffer[i] = c;
      prev_was_letter = 0;
    }
    i++;
  }

  if (s[i] != '\0')
  {
    __ESBMC_assert(0, "String too long for title() - exceeds 255 characters");
  }

  buffer[i] = '\0';

  return buffer;
}

// Python string count - count non-overlapping occurrences of `sub` in `s`.
// Matches the Python semantics: empty `sub` returns len(s) + 1 (counts
// gaps including before-first and after-last). Bounded to 256 chars on
// the receiver to keep the symbolic loop tractable for BMC; longer
// strings trip an explicit assertion rather than silently truncating.
size_t __python_str_count(const char *s, const char *sub)
{
__ESBMC_HIDE:;
  if (!s || !sub)
    return 0;

  size_t s_len = __python_strnlen_bounded(s, 256);
  size_t sub_len = __python_strnlen_bounded(sub, 256);

  if (sub_len == 0)
    return __python_str_codepoint_len(s) + 1;

  if (sub_len > s_len)
    return 0;

  size_t count = 0;
  size_t i = 0;
  while (i + sub_len <= s_len)
  {
    size_t j = 0;
    while (j < sub_len && s[i + j] == sub[j])
      j++;
    if (j == sub_len)
    {
      count++;
      i += sub_len;
    }
    else
    {
      i++;
    }
  }
  return count;
}

int __python_str_find(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  // str.find('') = 0
  if (s2[0] == '\0')
    return 0;

  size_t len_s = __python_strnlen_bounded(s1, 1024);
  size_t len_sub = __python_strnlen_bounded(s2, 1024);

  __ESBMC_assert(len_s <= INT_MAX, "string too long for find()");

  if (len_sub > len_s)
    return -1;

  size_t i = 0;
  while (i + len_sub <= len_s)
  {
    if (strncmp(s1 + i, s2, len_sub) == 0)
      return (int)i;
    i++;
  }

  return -1;
}

int __python_str_find_range(const char *s1, const char *s2, int start, int end)
{
__ESBMC_HIDE:;
  size_t len_s = __python_strnlen_bounded(s1, 1024);
  size_t len_sub = __python_strnlen_bounded(s2, 1024);

  __ESBMC_assert(len_s <= INT_MAX, "string too long for find()");

  __python_str_normalize_range(&start, &end, len_s);

  if (len_sub == 0)
    return (start <= end) ? start : -1;

  if (end - start < (int)len_sub)
    return -1;

  size_t start_u = (size_t)start;
  size_t end_u = (size_t)end;

  size_t i = start_u;
  while (i + len_sub <= end_u)
  {
    if (strncmp(s1 + i, s2, len_sub) == 0)
      return (int)i;
    i++;
  }

  return -1;
}

int __python_str_rfind(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  size_t len_s = __python_strnlen_bounded(s1, 1024);
  size_t len_sub = __python_strnlen_bounded(s2, 1024);

  __ESBMC_assert(len_s <= INT_MAX, "string too long for rfind()");

  // str.rfind('') = len(s1)
  if (s2[0] == '\0')
    return (int)len_s;

  if (len_sub > len_s)
    return -1;

  size_t start = len_s - len_sub;
  size_t i = start + 1;
  while (i-- > 0)
  {
    if (strncmp(s1 + i, s2, len_sub) == 0)
      return (int)i;
  }

  return -1;
}

int __python_str_rfind_range(const char *s1, const char *s2, int start, int end)
{
__ESBMC_HIDE:;
  size_t len_s = __python_strnlen_bounded(s1, 1024);
  size_t len_sub = __python_strnlen_bounded(s2, 1024);

  __ESBMC_assert(len_s <= INT_MAX, "string too long for rfind()");

  __python_str_normalize_range(&start, &end, len_s);

  if (len_sub == 0)
    return (start <= end) ? end : -1;

  if (end - start < (int)len_sub)
    return -1;

  size_t start_u = (size_t)start;
  size_t end_u = (size_t)end;
  size_t i = end_u - len_sub + 1;

  while (i-- > start_u)
  {
    if (strncmp(s1 + i, s2, len_sub) == 0)
      return (int)i;
  }

  return -1;
}

// The search models above count bytes. Their _cp variants take and return
// character positions: a byte 0b10xxxxxx continues a character.
static int __python_str_char_index(const char *s, int offset)
{
__ESBMC_HIDE:;
  if (offset < 0)
    return offset;
  int index = 0;
  for (int i = 0; i < offset; i++)
    if (((unsigned char)s[i] & 0xC0) != 0x80)
      index++;
  return index;
}

// Where the character at `index` starts, or as far past the end as it is.
static int __python_str_char_offset(const char *s, int index)
{
__ESBMC_HIDE:;
  int offset = 0;
  while (index > 0 && s[offset])
  {
    index--;
    offset++;
    while (((unsigned char)s[offset] & 0xC0) == 0x80)
      offset++;
  }
  return offset + index;
}

int __python_str_find_cp(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  return __python_str_char_index(s1, __python_str_find(s1, s2));
}

int __python_str_rfind_cp(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  return __python_str_char_index(s1, __python_str_rfind(s1, s2));
}

int __python_str_find_range_cp(
  const char *s1,
  const char *s2,
  int start,
  int end)
{
__ESBMC_HIDE:;
  __python_str_normalize_range(&start, &end, __python_str_codepoint_len(s1));
  start = __python_str_char_offset(s1, start);
  end = __python_str_char_offset(s1, end);
  return __python_str_char_index(
    s1, __python_str_find_range(s1, s2, start, end));
}

int __python_str_rfind_range_cp(
  const char *s1,
  const char *s2,
  int start,
  int end)
{
__ESBMC_HIDE:;
  __python_str_normalize_range(&start, &end, __python_str_codepoint_len(s1));
  start = __python_str_char_offset(s1, start);
  end = __python_str_char_offset(s1, end);
  return __python_str_char_index(
    s1, __python_str_rfind_range(s1, s2, start, end));
}

char *__python_str_replace(
  const char *s,
  const char *old_sub,
  const char *new_sub,
  int count)
{
__ESBMC_HIDE:;
  if (!s || !old_sub || !new_sub)
    return (char *)s;

  if (count == 0)
    return (char *)s;

  // Get string lengths
  size_t old_len = __python_strnlen_bounded(old_sub, 256);
  size_t new_len = __python_strnlen_bounded(new_sub, 256);
  size_t len_s = __python_strnlen_bounded(s, 1024);

  // Bound assumptions for ESBMC - limit string sizes to reasonable values
  __ESBMC_assert(len_s <= 1024, "len_s bounds");
  __ESBMC_assert(old_len <= 256, "old_len bounds");
  __ESBMC_assert(new_len <= 256, "new_len bounds");

  if (old_len == 0)
  {
    size_t slots = len_s + 1;
    size_t replacements = slots;
    if (count > 0 && (size_t)count < slots)
      replacements = (size_t)count;

    size_t result_len = (size_t)len_s + (size_t)replacements * (size_t)new_len;
    char *buffer = __ESBMC_alloca(result_len + 1);

    size_t pos = 0;
    size_t idx = 0;

    while (idx < len_s)
    {
      if (idx < replacements)
      {
        size_t k = 0;
        while (k < new_len)
        {
          buffer[pos] = new_sub[k];
          pos++;
          k++;
        }
      }

      buffer[pos] = s[idx];
      pos++;
      idx++;
    }

    if (len_s < replacements)
    {
      size_t k = 0;
      while (k < new_len)
      {
        buffer[pos] = new_sub[k];
        pos++;
        k++;
      }
    }

    buffer[pos] = '\0';
    return buffer;
  }

  // The scan records its decision at every position it steps over, so the copy
  // loop below can reuse it instead of re-running strncmp there; under
  // symbolic execution the second scan unwinds in full just like the first.
  // Marking in place rather than pre-zeroing keeps this to one loop: the copy
  // loop treats everything at or past scan_end as a non-match, which covers
  // both the tail this loop cannot reach and an early exit on count.
  char *is_match = __ESBMC_alloca(len_s + 1);

  int remaining = count;
  size_t occurrences = 0;
  size_t i = 0;
  while (i + old_len <= len_s)
  {
    if ((remaining != 0) && strncmp(s + i, old_sub, old_len) == 0)
    {
      is_match[i] = 1;
      occurrences++;
      i += old_len;
      if (remaining > 0)
        remaining--;
      if (remaining == 0)
        break;
      continue;
    }
    is_match[i] = 0;
    i++;
  }
  size_t scan_end = i;

  long long diff = (long long)new_len - (long long)old_len;
  long long result_len_signed =
    (long long)len_s + (long long)occurrences * diff;
  if (result_len_signed < 0)
    result_len_signed = 0;
  size_t result_len = (size_t)result_len_signed;
  char *buffer = __ESBMC_alloca(result_len + 1);

  i = 0;
  size_t pos = 0;

  // Both loops walk the same positions with the same skip rule, so the marks
  // left above land exactly where this one would have matched.
  while (i < len_s)
  {
    if (i < scan_end && is_match[i])
    {
      size_t k = 0;
      while (k < new_len)
      {
        buffer[pos] = new_sub[k];
        pos++;
        k++;
      }
      i = i + old_len;
    }
    else
    {
      buffer[pos] = s[i];
      pos++;
      i++;
    }
  }

  buffer[pos] = '\0';
  return buffer;
}

// Copy str[start, end) into a fresh NUL-terminated __ESBMC_alloca buffer and
// append it as the next list element. Each token gets its own allocation (the
// frontend reads element pointers independently); __ESBMC_alloca survives the
// function return (see python_list.cpp), so the buffer stays valid.
static void __python_str_split_emit(
  PyObject *items,
  size_t *count,
  const char *str,
  size_t start,
  size_t end)
{
__ESBMC_HIDE:;
  size_t tok_len = end - start;
  char *buf = __ESBMC_alloca(tok_len + 1);
  size_t k = 0;
  while (k < tok_len)
  {
    buf[k] = str[start + k];
    k++;
  }
  buf[tok_len] = '\0';
  // One store: field by field at a symbolic index, each field is a whole
  // array update, and the symbolic split solves several times slower.
  items[*count] = (PyObject){buf, 0, 0, tok_len + 1};
  (*count)++;
}

PyObject *__ESBMC_create_inf_obj();

// Python string split - splits a string by separator and returns a Python list
// (PyListObject*) of the substring tokens. Mirrors CPython semantics and the
// constant-fold path in python_list.cpp::build_split_list:
//   - sep == "" (str.split() / sep=None): split on whitespace runs, drop empty
//     tokens.
//   - non-empty sep: split on each occurrence, keep empty tokens.
//   - maxsplit >= 0 caps the number of splits; the remainder becomes the final
//     token. maxsplit < 0 means unlimited.
//
// The string is traversed with a single monotonic scan (O(n)); each token is
// copied into its own buffer. Keeping the scan linear (rather than re-searching
// from each token start) matters under tight --unwind bounds.
static struct __ESBMC_PyListObj *__python_split_impl(
  const char *str,
  const char *sep,
  long long maxsplit,
  _Bool str_ws)
{
__ESBMC_HIDE:;
  if (!str)
    return (PyListObject *)0;
  if (!sep)
    return (PyListObject *)0;

  size_t len_sep = __python_strnlen_bounded(sep, 64);
  size_t len_str = __python_strnlen_bounded(str, ESBMC_PY_STRNLEN_BOUND);

  // Unbounded typed storage, as __ESBMC_list_create gives: an append to the
  // result writes past the tokens, and a token pointer read back from bytes
  // would point at every token.
  PyObject *items = __ESBMC_create_inf_obj();
  PyListObject *list = __ESBMC_alloca(sizeof(PyListObject));
  size_t count = 0;

  if (len_sep == 0)
  {
    // Whitespace split: collapse runs and drop empty tokens.
    long long splits = 0;
    size_t i = 0;
    while (i < len_str)
    {
      while (i < len_str)
      {
        size_t length = __python_ws_len(str + i, str_ws);
        if (!length)
          break;
        i += length;
      }
      if (i == len_str)
        break;

      size_t start = i;
      if (maxsplit >= 0 && splits >= maxsplit)
      {
        // Remainder is a single token kept verbatim. Leading whitespace was
        // already skipped above; CPython keeps any trailing whitespace here
        // (e.g. 'a  b  '.split(None, 1) == ['a', 'b  ']).
        __python_str_split_emit(items, &count, str, start, len_str);
        break;
      }

      while (i < len_str && !__python_ws_len(str + i, str_ws))
        i++;
      __python_str_split_emit(items, &count, str, start, i);
      splits++;
    }
  }
  else
  {
    // Explicit separator: one linear scan, keeping empty tokens.
    long long splits = 0;
    size_t start = 0;
    size_t i = 0;
    while (i + len_sep <= len_str)
    {
      if (maxsplit >= 0 && splits >= maxsplit)
        break;

      size_t j = 0;
      while (j < len_sep && str[i + j] == sep[j])
        j++;

      if (j == len_sep)
      {
        __python_str_split_emit(items, &count, str, start, i);
        i += len_sep;
        start = i;
        splits++;
      }
      else
        i++;
    }

    // Final token: the remainder of the string.
    __python_str_split_emit(items, &count, str, start, len_str);
  }

  list->type = NULL;
  list->is_tuple = false;
  list->may_nest = &__ESBMC_list_nest_no;
  list->slot = NULL;
  list->items = items;
  list->size = count;
  return list;
}

struct __ESBMC_PyListObj *
__python_str_split(const char *str, const char *sep, long long maxsplit)
{
__ESBMC_HIDE:;
  return __python_split_impl(str, sep, maxsplit, 1);
}

struct __ESBMC_PyListObj *
__python_bytes_split(const char *str, const char *sep, long long maxsplit)
{
__ESBMC_HIDE:;
  return __python_split_impl(str, sep, maxsplit, 0);
}

// Python int() builtin - converts string to integer.
// Returns a 64-bit value: Python ints are modelled as 64-bit everywhere else
// in the frontend (type_handler::get_typet("int")), so a 32-bit return here
// makes the result symbol 32-bit and truncates a string pointer that is later
// rebound through it (e.g. `a, b = s.split('-'); a = int(a)`). See issue #5159.
/// Value of @p c as an alphanumeric digit (0-9, a-z, A-Z), or -1 when it is
/// not one. The caller applies the base bound.
static int __python_digit_value(unsigned char c)
{
__ESBMC_HIDE:;
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'z')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'Z')
    return c - 'A' + 10;
  return -1;
}

static _Bool __python_is_space(char c)
{
__ESBMC_HIDE:;
  return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' ||
         c == '\r';
}

static const char *__python_skip_space(const char *s)
{
__ESBMC_HIDE:;
  while (__python_is_space(*s))
    s++;
  return s;
}

/// Whether @p s starts with `0` and the prefix letter @p lower in either case.
static _Bool __python_has_prefix(const char *s, char lower)
{
__ESBMC_HIDE:;
  return s[0] == '0' && (s[1] == lower || s[1] == lower - 'a' + 'A');
}

/// Whether @p s starts with the prefix of @p prefix_base, which then becomes
/// @p *base if it was still 0.
static _Bool __python_takes_prefix(const char *s, int *base, int prefix_base)
{
__ESBMC_HIDE:;
  const char lower = prefix_base == 16 ? 'x' : prefix_base == 2 ? 'b' : 'o';
  if ((*base != 0 && *base != prefix_base) || !__python_has_prefix(s, lower))
    return 0;
  *base = prefix_base;
  return 1;
}

/// Resolves base 0 from the literal's prefix and skips a prefix that matches
/// @p *base; returns the first character after it.
static const char *__python_base_prefix(const char *s, int *base)
{
__ESBMC_HIDE:;
  if (
    __python_takes_prefix(s, base, 16) || __python_takes_prefix(s, base, 2) ||
    __python_takes_prefix(s, base, 8))
    return s + 2;
  if (*base == 0)
    *base = 10;
  return s;
}

/// Whether @p s starts with a 0 that a nonzero digit follows, which base 0
/// rejects: int("010", 0).
static _Bool __python_zero_led_nonzero(const char *s)
{
__ESBMC_HIDE:;
  if (*s != '0')
    return 0;
  while (*s == '0' || *s == '_')
    s++;
  return *s >= '1' && *s <= '9';
}

/// Folds the digits at @p *sp, times @p sign, into @p *result, advancing @p *sp
/// past them and any trailing whitespace. Sets @p *overflow if a long long is
/// too narrow for the value; returns whether the digits are well formed.
static _Bool __python_parse_digits(
  const char **sp,
  int base,
  int sign,
  _Bool prefix_consumed,
  long long *result,
  _Bool *overflow)
{
__ESBMC_HIDE:;
  const char *s = *sp;
  _Bool found_digit = 0;

  while (*s)
  {
    unsigned char c = (unsigned char)*s;

    /* PEP 515: in the int() constructor a single underscore may separate
     * digits and may follow a base specifier, but may not lead, trail, or
     * double. */
    if (c == '_')
    {
      const int next = __python_digit_value((unsigned char)*(s + 1));
      if ((!found_digit && !prefix_consumed) || next < 0 || next >= base)
        return 0;
      s++;
      continue;
    }

    int digit_value = __python_digit_value(c);

    /* Whitespace may only follow the digits; the caller rejects anything
     * after it. */
    if (digit_value < 0 && __python_is_space(c))
      break;
    if (digit_value < 0)
      return 0;
    if (digit_value >= base)
    {
      if (found_digit)
        break;
      return 0;
    }

    found_digit = 1;
    *overflow |= __builtin_mul_overflow(*result, base, result);
    *overflow |= __builtin_add_overflow(*result, sign * digit_value, result);
    s++;
  }

  *sp = __python_skip_space(s);
  return found_digit;
}

/// Parses int(s, base) into @p *result and returns whether Python accepts the
/// text; for @p *overflow see __python_parse_digits.
static _Bool
__python_int_parse(const char *s, int base, long long *result, _Bool *overflow)
{
__ESBMC_HIDE:;
  *result = 0;
  *overflow = 0;
  if (!s)
    return 1;

  if (base != 0 && (base < 2 || base > 36))
    return 0;

  s = __python_skip_space(s);

  int sign = 1;
  if (*s == '-' || *s == '+')
  {
    sign = *s == '-' ? -1 : 1;
    s++;
  }

  const char *number_begin = s;
  const _Bool base_zero = base == 0;
  s = __python_base_prefix(s, &base);
  if (base_zero && s == number_begin && __python_zero_led_nonzero(s))
    return 0;

  return __python_parse_digits(
           &s, base, sign, s != number_begin, result, overflow) &&
         *s == '\0';
}

/* A long long is unbounded under --ir, where the frontend clears @p bounded. */
long long __python_int(const char *s, int base, _Bool bounded)
{
__ESBMC_HIDE:;
  long long result;
  _Bool overflow;
  const _Bool valid = __python_int_parse(s, base, &result, &overflow);
  __ESBMC_assert(valid, "invalid literal for int()");
  __ESBMC_assert(!bounded || !overflow, "int() conversion overflow");
  return result;
}

/* Whether int(s, base) accepts s, so the caller can raise ValueError (#8705).
 */
_Bool __python_str_is_int(const char *s, int base)
{
__ESBMC_HIDE:;
  long long result;
  _Bool overflow;
  return __python_int_parse(s, base, &result, &overflow);
}

/// Scan a run of decimal digits starting at s[*i], folding them into *value and
/// advancing *i past the run. PEP 515 allows a single underscore between two
/// digits of the run; a leading, trailing or doubled one is rejected. Returns
/// the digit count, or -1 on a misplaced underscore.
static int
__python_scan_digit_run(const char *s, size_t len, size_t *i, double *value)
{
__ESBMC_HIDE:;
  int digits = 0;

  while (*i < len)
  {
    if (s[*i] == '_')
    {
      if (digits == 0 || *i + 1 >= len || s[*i + 1] < '0' || s[*i + 1] > '9')
        return -1;
      (*i)++;
      continue;
    }

    if (s[*i] < '0' || s[*i] > '9')
      break;

    *value = *value * 10.0 + (double)(s[*i] - '0');
    digits++;
    (*i)++;
  }

  return digits;
}

// Shared core for float(str): validates `s` as a Python float literal and, when
// valid, writes the parsed value to *out. Returns 1 on success, 0 otherwise.
// The accepted grammar is a subset of CPython's float(): optional surrounding
// ASCII whitespace, an optional sign, and a decimal mantissa with at least one
// digit and at most one '.'. Scientific notation, inf and nan are handled by
// the frontend's compile-time strtod paths (string literals and constant
// symbols); this runtime model deliberately stays a single bounded scan over
// the string so it remains cheap on nondeterministic inputs.
static _Bool __python_parse_float(const char *s, double *out)
{
__ESBMC_HIDE:;
  *out = 0.0;
  if (!s)
    return 0;

  size_t len = __python_strnlen_bounded(s, ESBMC_PY_STRNLEN_BOUND);
  size_t i = 0;

  while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' ||
                     s[i] == '\v' || s[i] == '\f' || s[i] == '\r'))
    i++;

  int sign = 1;
  if (i < len && (s[i] == '+' || s[i] == '-'))
  {
    if (s[i] == '-')
      sign = -1;
    i++;
  }

  // Accumulate integer and fractional digits into a single mantissa and divide
  // by 10^(fractional digit count) exactly once at the end. A single rounding
  // step matches std::strtod for short decimal literals, so float("0.3") on a
  // variable agrees with the compile-time strtod path; the alternative of
  // accumulating with a repeatedly-scaled 0.1 weight compounds rounding error.
  double value = 0.0;
  double divisor = 1.0;

  const int int_digits = __python_scan_digit_run(s, len, &i, &value);
  if (int_digits < 0)
    return 0;

  int frac_digits = 0;
  if (i < len && s[i] == '.')
  {
    i++;
    frac_digits = __python_scan_digit_run(s, len, &i, &value);
    if (frac_digits < 0)
      return 0;
    for (int k = 0; k < frac_digits; k++)
      divisor *= 10.0;
  }

  if (int_digits == 0 && frac_digits == 0)
    return 0;

  while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' ||
                     s[i] == '\v' || s[i] == '\f' || s[i] == '\r'))
    i++;

  if (i != len)
    return 0;

  *out = (double)sign * (value / divisor);
  return 1;
}

// Python float() builtin - converts a string to a double. Returns 0.0 when the
// string is not a valid float literal; callers gate the conversion on
// __python_str_is_float() and raise ValueError on the invalid path.
double __python_str_to_float(const char *s)
{
__ESBMC_HIDE:;
  double value;
  __python_parse_float(s, &value);
  return value;
}

// Returns 1 iff `s` is a valid Python float literal accepted by
// __python_str_to_float, else 0.
_Bool __python_str_is_float(const char *s)
{
__ESBMC_HIDE:;
  double value;
  return __python_parse_float(s, &value);
}

// Python chr() builtin - converts Unicode code point to string
char *__python_chr(int codepoint)
{
__ESBMC_HIDE:;
  if (codepoint < 0 || codepoint > 0x10FFFF)
  {
    __ESBMC_assert(0, "chr() arg not in range(0x110000)");
    return (char *)0;
  }

  char *buffer = __ESBMC_alloca(5);

  if (codepoint <= 0x7F)
  {
    buffer[0] = (char)codepoint;
    buffer[1] = '\0';
    return buffer;
  }

  if (codepoint <= 0x7FF)
  {
    buffer[0] = (char)(0xC0 | (codepoint >> 6));
    buffer[1] = (char)(0x80 | (codepoint & 0x3F));
    buffer[2] = '\0';
    return buffer;
  }

  // CPython's chr() accepts a surrogate (U+D800..U+DFFF); it takes the
  // 3-byte form like any other BMP code point, which ord() decodes back.
  if (codepoint <= 0xFFFF)
  {
    buffer[0] = (char)(0xE0 | (codepoint >> 12));
    buffer[1] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
    buffer[2] = (char)(0x80 | (codepoint & 0x3F));
    buffer[3] = '\0';
    return buffer;
  }

  buffer[0] = (char)(0xF0 | (codepoint >> 18));
  buffer[1] = (char)(0x80 | ((codepoint >> 12) & 0x3F));
  buffer[2] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
  buffer[3] = (char)(0x80 | (codepoint & 0x3F));
  buffer[4] = '\0';
  return buffer;
}

// Python repr() of a str: quoted with ' unless the text holds ' and no ",
// with \\, the quote, \t \n \r escaped and other control bytes as \xNN.
// Which non-ASCII characters CPython escapes depends on the Unicode database,
// so a byte above 0x7F leaves the result unconstrained (#7559).
char *__python_str_repr(const char *s)
{
__ESBMC_HIDE:;
  size_t len = strlen(s);
  _Bool has_single = 0, has_double = 0, ascii = 1;
  for (size_t i = 0; i < len; i++)
  {
    unsigned char c = (unsigned char)s[i];
    if (c == '\'')
      has_single = 1;
    else if (c == '"')
      has_double = 1;
    else if (c > 0x7F)
      ascii = 0;
  }

  // No escape takes more than 4 output bytes per input byte.
  size_t cap = 4 * len + 3;
  char *out = __ESBMC_alloca(cap);
  if (!ascii)
  {
    out[cap - 1] = '\0';
    return out;
  }

  const char quote = has_single && !has_double ? '"' : '\'';
  const char *hex = "0123456789abcdef";
  size_t j = 0;
  out[j++] = quote;
  for (size_t i = 0; i < len; i++)
  {
    unsigned char c = (unsigned char)s[i];
    if (c == (unsigned char)quote || c == '\\')
    {
      out[j++] = '\\';
      out[j++] = (char)c;
    }
    else if (c == '\t' || c == '\n' || c == '\r')
    {
      out[j++] = '\\';
      out[j++] = c == '\t' ? 't' : c == '\n' ? 'n' : 'r';
    }
    else if (c < 0x20 || c == 0x7F)
    {
      out[j++] = '\\';
      out[j++] = 'x';
      out[j++] = hex[c >> 4];
      out[j++] = hex[c & 0xF];
    }
    else
      out[j++] = (char)c;
  }
  out[j++] = quote;
  out[j] = '\0';
  return out;
}

// Python ord() - the code point of the first character of `s`, decoded from
// the UTF-8 that __python_chr produces. Byte-wise slicing can leave a lead
// byte without its continuation bytes, so decoding stops at the first byte
// that is not one; the NUL terminator never is, which keeps reads in bounds.
long long __python_ord(const char *s)
{
__ESBMC_HIDE:;
  const unsigned char *u = (const unsigned char *)s;
  if (u[0] < 0xC0)
    return u[0];

  // Unrolled rather than looped, so a small --unwind cannot cut it short.
  const int len = u[0] < 0xE0 ? 2 : u[0] < 0xF0 ? 3 : 4;
  int cp = u[0] & (0x7F >> len);
  if ((u[1] & 0xC0) != 0x80)
    return u[0];
  cp = (cp << 6) | (u[1] & 0x3F);
  if (len == 2)
    return cp;
  if ((u[2] & 0xC0) != 0x80)
    return u[0];
  cp = (cp << 6) | (u[2] & 0x3F);
  if (len == 3)
    return cp;
  if ((u[3] & 0xC0) != 0x80)
    return u[0];
  return (cp << 6) | (u[3] & 0x3F);
}

// Python string concatenation - combines two strings
char *__python_str_concat(const char *s1, const char *s2)
{
__ESBMC_HIDE:;
  if (!s1 && !s2)
    return (char *)0;

  if (!s1)
    s1 = "";
  if (!s2)
    s2 = "";

  char *buffer = __ESBMC_alloca(512);

  size_t i = 0;
  size_t pos = 0;

  // Copy first string
  while (pos < 511 && s1[i])
  {
    buffer[pos] = s1[i];
    pos++;
    i++;
  }

  if (s1[i] != '\0')
  {
    __ESBMC_assert(0, "String concatenation overflow - first string too long");
    buffer[511] = '\0';
    return buffer;
  }

  // Copy second string
  i = 0;
  while (pos < 511 && s2[i])
  {
    buffer[pos] = s2[i];
    pos++;
    i++;
  }

  if (s2[i] != '\0')
  {
    __ESBMC_assert(
      0, "String concatenation overflow - result exceeds 511 characters");
  }

  buffer[pos] = '\0';
  return buffer;
}

// Python str.join - concatenates the elements of `list` separated by `sep`.
// Empty / NULL list returns "". NULL sep is treated as "". An int, float or
// bool element is a TypeError, as in CPython. An element whose `value` is NULL
// is silently skipped; CPython raises TypeError there too, but the rest of the
// str.* OM family takes the same lenient stance. Mirrors the 511-byte
// fixed-buffer pattern used by __python_str_concat: overflow is detected by
// checking that the input was fully drained when an inner loop exits, not by
// inspecting the final pos.
char *__python_str_join(
  const char *sep,
  struct __ESBMC_PyListObj *list,
  size_t int_type_id,
  size_t float_type_id,
  size_t bool_type_id)
{
__ESBMC_HIDE:;
  char *buffer = __ESBMC_alloca(512);
  buffer[0] = '\0';

  if (!list || list->size == 0)
    return buffer;

  if (!sep)
    sep = "";

  size_t pos = 0;
  size_t i = 0;
  while (i < list->size)
  {
    if (i > 0)
    {
      size_t j = 0;
      while (pos < 511 && sep[j])
      {
        buffer[pos] = sep[j];
        pos++;
        j++;
      }
      __ESBMC_assert(sep[j] == '\0', "join: result exceeds 511 characters");
    }

    size_t type_id = list->items[i].type_id;
    __ESBMC_assert(
      type_id != int_type_id && type_id != float_type_id &&
        type_id != bool_type_id,
      "TypeError: sequence item: expected str instance");

    const char *s = (const char *)list->items[i].value;
    if (s)
    {
      size_t k = 0;
      while (pos < 511 && s[k])
      {
        buffer[pos] = s[k];
        pos++;
        k++;
      }
      __ESBMC_assert(s[k] == '\0', "join: result exceeds 511 characters");
    }

    i++;
  }

  buffer[pos] = '\0';
  return buffer;
}

// sep.join(s) for a str s: its characters with sep between them.
char *__python_str_join_chars(const char *sep, const char *s)
{
__ESBMC_HIDE:;
  char *buffer = __ESBMC_alloca(512);
  size_t pos = 0;
  size_t i = 0;
  while (s[i])
  {
    // A byte 0b10xxxxxx continues a character.
    if (i > 0 && ((unsigned char)s[i] & 0xC0) != 0x80)
    {
      size_t j = 0;
      while (pos < 511 && sep[j])
      {
        buffer[pos] = sep[j];
        pos++;
        j++;
      }
      __ESBMC_assert(sep[j] == '\0', "join: result exceeds 511 characters");
    }
    __ESBMC_assert(pos < 511, "join: result exceeds 511 characters");
    buffer[pos] = s[i];
    pos++;
    i++;
  }
  buffer[pos] = '\0';
  return buffer;
}

char *__python_int_to_str(long long v);
char *__python_bool_to_str(_Bool b);
char *__python_float_to_str(double v);

// Appends `s` to `out` at `*pos`, keeping the last byte for the NUL; false
// when it does not fit.
static _Bool
__python_repr_append(char *out, size_t *pos, size_t cap, const char *s)
{
__ESBMC_HIDE:;
  for (size_t k = 0; s[k]; k++)
  {
    if (*pos + 1 >= cap)
      return 0;
    out[(*pos)++] = s[k];
  }
  return 1;
}

// An unconstrained str in a buffer of `size` bytes.
static char *__python_unknown_str(size_t size)
{
__ESBMC_HIDE:;
  char *s = __ESBMC_alloca(size);
  s[size - 1] = '\0';
  return s;
}

// Python repr() of a list, which str() of a list also is: each element's
// repr, separated by ", ", in brackets, or in parentheses for a list built by
// tuple(x). An element of any other type (None, a nested list, an object), or a
// result longer than the buffer, gives the unconstrained string of
// `unknown_size` bytes a nondet str has. An int beyond 64 bits is refused.
char *__python_list_repr(
  const struct __ESBMC_PyListObj *l,
  size_t int_type_id,
  size_t float_type_id,
  size_t bool_type_id,
  size_t str_type_id,
  size_t unknown_size)
{
__ESBMC_HIDE:;
  const size_t cap = 512;
  char *out = __ESBMC_alloca(cap);
  size_t pos = 0;
  const _Bool tuple = l->is_tuple;
  out[pos++] = tuple ? '(' : '[';
  for (size_t i = 0; i < l->size; i++)
  {
    if (i > 0 && !__python_repr_append(out, &pos, cap, ", "))
      return __python_unknown_str(unknown_size);
    const char *s;
    if (!l->items)
      s = __python_int_to_str(l->slot[i].v);
    else
    {
      const PyObject *o = &l->items[i];
      if (o->type_id == str_type_id)
        s = __python_str_repr((const char *)o->value);
      else if (o->type_id == bool_type_id)
        s = __python_bool_to_str(*(const _Bool *)o->value);
      else if (o->type_id == int_type_id && o->size == sizeof(long long))
        s = __python_int_to_str(*(const long long *)o->value);
      else if (o->type_id == float_type_id && o->size == sizeof(double))
        s = __python_float_to_str(*(const double *)o->value);
      else
        return __python_unknown_str(unknown_size);
    }
    if (!__python_repr_append(out, &pos, cap, s))
      return __python_unknown_str(unknown_size);
  }
  if (tuple && l->size == 1 && !__python_repr_append(out, &pos, cap, ","))
    return __python_unknown_str(unknown_size);
  if (!__python_repr_append(out, &pos, cap, tuple ? ")" : "]"))
    return __python_unknown_str(unknown_size);
  out[pos] = '\0';
  return out;
}

// Python repr() of a set, whose elements `l` holds. Python leaves the order of
// the elements open, so with more than one the string is unconstrained.
char *__python_set_repr(
  const struct __ESBMC_PyListObj *l,
  size_t int_type_id,
  size_t float_type_id,
  size_t bool_type_id,
  size_t str_type_id,
  size_t unknown_size)
{
__ESBMC_HIDE:;
  if (l->size == 0)
    return "set()";
  if (l->size > 1)
    return __python_unknown_str(unknown_size);
  char *out = __python_list_repr(
    l, int_type_id, float_type_id, bool_type_id, str_type_id, unknown_size);
  size_t end = 0;
  while (out[end])
    end++;
  // An unconstrained string may be too short for the braces.
  if (end >= 2)
  {
    out[0] = '{';
    out[end - 1] = '}';
  }
  return out;
}

// Python string repetition - repeats a string count times
char *__python_str_repeat(const char *s, long long count)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)0;

  if (count <= 0)
  {
    char *empty = __ESBMC_alloca(1);
    empty[0] = '\0';
    return empty;
  }

  size_t len = __python_strnlen_bounded(s, ESBMC_PY_STRNLEN_BOUND);
  size_t count_u = (size_t)count;

  // Bound checks to keep buffers finite
  __ESBMC_assert(
    count_u <= ESBMC_PY_STRNLEN_BOUND, "String repetition count too large");

  size_t total = len * count_u;
  __ESBMC_assert(
    total <= ESBMC_PY_STRNLEN_BOUND, "String repetition result too large");

  char *buffer = __ESBMC_alloca(total + 1);

  size_t pos = 0;
  size_t i = 0;
  while (i < count_u)
  {
    size_t j = 0;
    while (j < len)
    {
      buffer[pos++] = s[j];
      ++j;
    }
    ++i;
  }

  buffer[pos] = '\0';
  return buffer;
}

char *__python_str_slice(
  const char *s,
  long long start,
  long long end,
  long long step)
{
__ESBMC_HIDE:;
  // The copy below takes result_len <= len bytes, fewer than are left in the
  // object, so this bounds it when len is symbolic (#10395). It is read before
  // any branch, which keeps it concrete when the object's size is.
  const size_t room =
    __ESBMC_get_object_size(s) - (size_t)__ESBMC_POINTER_OFFSET(s);
  if (!s)
    return (char *)0;

  size_t len = __python_strnlen_bounded(s, ESBMC_PY_STRNLEN_BOUND);

  // Clamp bounds following Python slice semantics
  if (start < 0)
    start = (long long)len + start;
  if (start < 0)
    start = (step > 0) ? 0 : -1;
  if (start >= 0 && (size_t)start > len)
    start = (step > 0) ? (long long)len : (long long)len - 1;

  if (end < 0)
    end = (long long)len + end;
  if (end < 0)
    end = (step > 0) ? 0 : -1;
  if (end >= 0 && (size_t)end > len)
    end = (long long)len;

  // Calculate result length
  long long result_len = 0;
  if (step > 0 && end > start)
    result_len = (end - start + step - 1) / step;
  else if (step < 0 && start > end)
    result_len = (start - end + (-step) - 1) / (-step);

  if (result_len <= 0)
  {
    char *empty = __ESBMC_alloca(1);
    empty[0] = '\0';
    return empty;
  }

  char *buffer = __ESBMC_alloca((size_t)result_len + 1);

  long long src_idx = start;
  size_t dst_idx = 0;
  while (dst_idx < (size_t)result_len && dst_idx < room)
  {
    buffer[dst_idx] = s[src_idx];
    src_idx += step;
    dst_idx++;
  }

  buffer[dst_idx] = '\0';
  return buffer;
}

// s[start:end:step] of a str, with the bounds counted in code points like
// len() and s[i]. __python_str_slice counts bytes.
char *__python_str_slice_cp(
  const char *s,
  long long start,
  long long end,
  long long step)
{
__ESBMC_HIDE:;
  if (!s)
    return (char *)0;

  long long len = (long long)__python_str_codepoint_len(s);
  if (start < 0)
    start += len;
  if (start < 0)
    start = (step > 0) ? 0 : -1;
  if (start > len)
    start = (step > 0) ? len : len - 1;

  if (end < 0)
    end += len;
  if (end < 0)
    end = (step > 0) ? 0 : -1;
  if (end > len)
    end = len;

  long long result_len = 0;
  if (step > 0 && end > start)
    result_len = (end - start + step - 1) / step;
  else if (step < 0 && start > end)
    result_len = (start - end + (-step) - 1) / (-step);

  char *buffer = __ESBMC_alloca(strlen(s) + 1);
  size_t dst = 0;
  for (long long i = 0; i < result_len; ++i)
  {
    long long want = start + i * step;
    size_t src = 0;
    long long seen = -1;
    for (; s[src]; ++src)
      if (((unsigned char)s[src] & 0xC0) != 0x80 && ++seen == want)
        break;
    buffer[dst++] = s[src++];
    while (s[src] && ((unsigned char)s[src] & 0xC0) == 0x80)
      buffer[dst++] = s[src++];
  }
  buffer[dst] = '\0';
  return buffer;
}

// s[i] of a str, for 0 <= i < __python_str_codepoint_len(s): the UTF-8 bytes
// of its i-th code point.
char *__python_str_codepoint_at(const char *s, long long i)
{
__ESBMC_HIDE:;
  long long start = 0;
  long long seen = -1;
  for (; s[start]; ++start)
    if (((unsigned char)s[start] & 0xC0) != 0x80 && ++seen == i)
      break;
  long long end = start + 1;
  while (s[end] && ((unsigned char)s[end] & 0xC0) == 0x80)
    ++end;
  return __python_str_slice(s, start, end, 1);
}

// Write digits[0, n) to dst in reverse and return n. n <= cap, and the
// concrete cap bounds the loop when n is symbolic.
static size_t
__python_emit_reversed(char *dst, const char *digits, size_t n, size_t cap)
{
__ESBMC_HIDE:;
  for (size_t i = 0; i < cap && i < n; ++i)
    dst[i] = digits[n - 1 - i];
  return n;
}

// Write the decimal digits of mag to dst and return their count. A 64-bit
// value has at most 20, so the loop is bounded for a symbolic mag.
static size_t __python_emit_decimal(char *dst, unsigned long long mag)
{
__ESBMC_HIDE:;
  char digits[20];
  size_t n = 0;
  do
  {
    digits[n++] = (char)('0' + mag % 10);
    mag /= 10;
  } while (n < 20 && mag > 0);
  return __python_emit_reversed(dst, digits, n, sizeof digits);
}

// |v| as an unsigned value. The cast sees only a non-negative operand, so
// --ir folds it; -(unsigned long long)v stays symbolic there and the digit
// loops over it never reach a constant bound.
static unsigned long long __python_magnitude(long long v)
{
  return v < 0 ? (unsigned long long)(-(v + 1)) + 1 : (unsigned long long)v;
}

// Write an int's text to buffer: digits[0, n) reversed, after a '-' for a
// negative int and "0<prefix>" when prefix is not NUL, padded on the left to
// width with fill, after the '-' for a '0' fill. n <= cap, a concrete bound.
static char *__python_layout_int(
  char *buffer,
  const char *digits,
  size_t n,
  size_t cap,
  int negative,
  char prefix,
  size_t width,
  char fill)
{
__ESBMC_HIDE:;
  size_t len = negative + (prefix ? 2 : 0) + n;
  size_t pad = width > len ? width - len : 0;
  size_t pos = 0;
  if (negative && fill == '0')
    buffer[pos++] = '-';
  for (size_t i = 0; i < width && i < pad; ++i)
    buffer[pos + i] = fill;
  pos += pad;
  if (negative && fill != '0')
    buffer[pos++] = '-';
  if (prefix)
  {
    buffer[pos++] = '0';
    buffer[pos++] = prefix;
  }

  pos += __python_emit_reversed(buffer + pos, digits, n, cap);

  buffer[pos] = '\0';
  return buffer;
}

// The conversions below hold 64 bits, but under --ir a long long is unbounded.
// Reject a value they would cut short. In the default mode the test folds to 0.
static void __python_require_int64(long long v)
{
__ESBMC_HIDE:;
  if (v < LLONG_MIN || v > LLONG_MAX)
  {
    __ESBMC_assert(0, "text of this int beyond 64 bits is not modelled");
    __ESBMC_assume(0);
  }
}

// Python int -> str. Matches str(int) for any 64-bit signed integer:
// decimal digits, leading '-' for negatives, NUL-terminated.
// Buffer fits the widest case: "-9223372036854775808" + NUL = 21 bytes.
char *__python_int_to_str(long long v)
{
__ESBMC_HIDE:;
  __python_require_int64(v);

  char *buffer = __ESBMC_alloca(21);

  if (v == 0)
  {
    buffer[0] = '0';
    buffer[1] = '\0';
    return buffer;
  }

  // Use unsigned magnitude so INT64_MIN is representable without overflow.
  int negative = v < 0;
  unsigned long long mag = __python_magnitude(v);

  size_t pos = 0;
  if (negative)
    buffer[pos++] = '-';

  pos += __python_emit_decimal(buffer + pos, mag);

  buffer[pos] = '\0';
  return buffer;
}

// format(v, "<fill><align><width>d"): '<', '^' and '>' put the padding after,
// around (the larger half after) and before the text, '=' between the sign
// and the digits.
char *__python_decimal_aligned(long long v, size_t width, char fill, char align)
{
__ESBMC_HIDE:;
  __python_require_int64(v);

  int negative = v < 0;
  unsigned long long mag = __python_magnitude(v);
  char digits[20];
  size_t n = __python_emit_decimal(digits, mag);
  size_t len = n + negative;
  size_t pad = width > len ? width - len : 0;
  size_t left = align == '<' ? 0 : align == '^' ? pad / 2 : pad;
  char *buffer = __ESBMC_alloca(width + sizeof digits + 2);

  size_t prefix = negative && align == '=';
  for (size_t i = 0; i < width && i < left; ++i)
    buffer[prefix + i] = fill;
  if (negative)
    buffer[prefix ? 0 : left] = '-';
  for (size_t i = 0; i < sizeof digits && i < n; ++i)
    buffer[left + negative + i] = digits[i];
  for (size_t i = 0; i < width && i < pad - left; ++i)
    buffer[left + len + i] = fill;
  buffer[pad + len] = '\0';
  return buffer;
}

// The digits of v in base 2^shift (1, 3 or 4), after a '-' for a negative v
// and "0<prefix>" when prefix is not NUL: bin, oct and hex when prefix is
// 'b', 'o' or 'x', format(v, "b"/"o"/"x"/"X") when it is NUL. The text is
// padded on the left to width with fill, after the '-' for a '0' fill. The
// buffer holds '-' + "0b" + 64 binary digits + NUL = 68 bytes, plus width.
char *__python_int_to_base(
  long long v,
  int shift,
  char prefix,
  _Bool upper,
  size_t width,
  char fill)
{
__ESBMC_HIDE:;
  __python_require_int64(v);

  char *buffer = __ESBMC_alloca(width + 68);

  int negative = v < 0;
  unsigned long long mag = __python_magnitude(v);
  unsigned long long mask = (1ULL << shift) - 1;
  // A concrete bound for a symbolic mag: 64, 22 or 16 digits.
  size_t cap = (64 + shift - 1) / shift;

  // Write the digits right-to-left.
  char digits[64];
  size_t n = 0;
  if (mag == 0)
    digits[n++] = '0';
  else
    for (; n < cap && mag != 0; ++n)
    {
      unsigned d = (unsigned)(mag & mask);
      digits[n] = (char)(d < 10 ? '0' + d : (upper ? 'A' : 'a') + (d - 10));
      mag >>= shift;
    }

  return __python_layout_int(
    buffer, digits, n, cap, negative, prefix, width, fill);
}

// The text of an int that --ir types wider than 64 bits, in base 10, or 2^shift
// when shift is not 0, laid out as above. Every digit of a constant is written;
// any other value would unwind the loop to its cap, so it must fit 64 bits.
char *__python_wide_int_to_base(
  signed _BitInt(512) v,
  int shift,
  char prefix,
  _Bool upper,
  size_t width,
  char fill)
{
__ESBMC_HIDE:;
  if (!__builtin_constant_p(v))
    return shift ? __python_int_to_base(v, shift, prefix, upper, width, fill)
                 : __python_decimal_aligned(
                     v, width, fill, fill == '0' ? '=' : '>');

  char digits[512];
  char *buffer = __ESBMC_alloca(width + sizeof digits + 4);
  int negative = v < 0;
  signed _BitInt(512) mag = negative ? -v : v;
  int base = shift ? 1 << shift : 10;

  size_t n = 0;
  do
  {
    int d = (int)(mag % base);
    digits[n++] = (char)(d < 10 ? '0' + d : (upper ? 'A' : 'a') + (d - 10));
    mag /= base;
  } while (n < sizeof digits && mag != 0);
  return __python_layout_int(
    buffer, digits, n, sizeof digits, negative, prefix, width, fill);
}

char *__python_int_to_bin(long long v)
{
__ESBMC_HIDE:;
  return __python_int_to_base(v, 1, 'b', 0, 0, ' ');
}

char *__python_int_to_hex(long long v)
{
__ESBMC_HIDE:;
  return __python_int_to_base(v, 4, 'x', 0, 0, ' ');
}

char *__python_int_to_oct(long long v)
{
__ESBMC_HIDE:;
  return __python_int_to_base(v, 3, 'o', 0, 0, ' ');
}

// Python bool -> str. Returns "True" / "False" with the usual capitalisation.
char *__python_bool_to_str(_Bool b)
{
__ESBMC_HIDE:;
  char *buffer = __ESBMC_alloca(6);
  if (b)
  {
    buffer[0] = 'T';
    buffer[1] = 'r';
    buffer[2] = 'u';
    buffer[3] = 'e';
    buffer[4] = '\0';
  }
  else
  {
    buffer[0] = 'F';
    buffer[1] = 'a';
    buffer[2] = 'l';
    buffer[3] = 's';
    buffer[4] = 'e';
    buffer[5] = '\0';
  }
  return buffer;
}

// Python float -> str: CPython's repr, exact where it is rendered at all.
char *__python_float_to_str(double v)
{
__ESBMC_HIDE:;
  char *buffer = __ESBMC_alloca(64);

  if (v != v)
  {
    buffer[0] = 'n';
    buffer[1] = 'a';
    buffer[2] = 'n';
    buffer[3] = '\0';
    return buffer;
  }

  size_t pos = 0;
  if (__builtin_signbit(v))
  {
    buffer[pos++] = '-';
    v = -v;
  }

  if (v > 1.7976931348623157e+308)
  {
    buffer[pos++] = 'i';
    buffer[pos++] = 'n';
    buffer[pos++] = 'f';
    buffer[pos] = '\0';
    return buffer;
  }

  // CPython prints the shortest string that reads back as v. Only two shapes
  // are rendered, each provably that string; anything else (scientific
  // notation, more than 6 fractional digits) is left unconstrained.
  // An integral v below 2**53 prints all its digits: a shorter decimal would
  // be a different, exactly representable integer.
  unsigned long long ip;
  unsigned long long frac_digits;
  if (v < 9007199254740992.0 && v == (double)(unsigned long long)v)
  {
    ip = (unsigned long long)v;
    frac_digits = 0;
  }
  // Below 2**32 half an ulp is under 5e-7, so at most one decimal with 6 or
  // fewer fractional digits reads back as v, and it is the shortest. The
  // read-back test is exact: ip * 10**6 + F stays below 2**53 and IEEE
  // division rounds correctly, exactly as float() parses the string.
  else if (v >= 1e-4 && v < 4294967296.0)
  {
    ip = (unsigned long long)v;
    // A rounding carry to 10**6 leaves an integer, which fails the check.
    frac_digits = (unsigned long long)((v - (double)ip) * 1000000.0 + 0.5);
    if ((double)(ip * 1000000 + frac_digits) / 1000000.0 != v)
      goto unrendered;
  }
  else
    goto unrendered;

  pos += __python_emit_decimal(buffer + pos, ip);

  buffer[pos++] = '.';
  if (frac_digits == 0)
    buffer[pos++] = '0';
  else
  {
    for (unsigned long long scale = 100000; scale > 0 && frac_digits > 0;
         scale /= 10)
    {
      buffer[pos++] = (char)('0' + frac_digits / scale);
      frac_digits %= scale;
    }
  }
  buffer[pos] = '\0';
  return buffer;

unrendered:
  // Any string CPython could print: none is shorter than "0.0" or longer than
  // the 24 characters of "-1.7976931348623157e+308".
  __ESBMC_assume(buffer[0] != '\0' && buffer[1] != '\0' && buffer[2] != '\0');
  buffer[24] = '\0';
  return buffer;
}

// format(v, '.<prec>f') for 0 <= prec <= 15, exact where it is rendered at all.
char *__python_float_to_fixed_str(double v, long long prec)
{
__ESBMC_HIDE:;
  // "-", 309 integral digits, "." and 15 fractional digits.
  char *buffer = __ESBMC_alloca(328);

  if (v != v)
  {
    buffer[0] = 'n';
    buffer[1] = 'a';
    buffer[2] = 'n';
    buffer[3] = '\0';
    return buffer;
  }

  size_t pos = 0;
  if (__builtin_signbit(v))
  {
    buffer[pos++] = '-';
    v = -v;
  }

  if (v > 1.7976931348623157e+308)
  {
    buffer[pos++] = 'i';
    buffer[pos++] = 'n';
    buffer[pos++] = 'f';
    buffer[pos] = '\0';
    return buffer;
  }

  unsigned long long scale = 1;
  for (long long i = 0; i < prec; ++i)
    scale *= 10;

  // CPython rounds the exact v * 10**prec half to even. That product is t + e:
  // fma gives the rounding error e of t exactly, and below 2**52 the fraction
  // of t and its distance r from one half are exact too.
  const double t = v * (double)scale;
  if (!(t < 4503599627370496.0))
    goto unrendered;
  const double e = __builtin_fma(v, (double)scale, -t);
  unsigned long long d = (unsigned long long)t;
  const double r = (t - (double)d) - 0.5;
  if (r > -e || (r == -e && (d & 1U)))
    ++d;

  unsigned long long ip = d / scale;
  unsigned long long frac = d % scale;

  pos += __python_emit_decimal(buffer + pos, ip);

  if (prec > 0)
  {
    buffer[pos++] = '.';
    for (unsigned long long s = scale / 10; s > 0; s /= 10)
    {
      buffer[pos++] = (char)('0' + frac / s);
      frac %= s;
    }
  }
  buffer[pos] = '\0';
  return buffer;

unrendered:
  __ESBMC_assume(buffer[0] != '\0');
  buffer[327] = '\0';
  return buffer;
}
