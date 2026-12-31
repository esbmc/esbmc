#include <assert.h>
#include <stddef.h>

int main(void)
{
  const char *text = "a\xe9\x7f\x80";
  assert(text[0] == 'a');
  assert(text[1] == (char)0xe9);
  assert((unsigned char)text[1] == 0xe9);
  assert(text[2] == 127);
  assert(text[3] == (char)0x80);
  assert(text[4] == 0);

  const char array[] = "\xe9";
  assert(text[1] == array[0]);

  const unsigned char *bytes = (const unsigned char *)text;
  assert(bytes[1] == 0xe9);

  const wchar_t *wide = L"\xffffffff";
  assert(wide[0] == (wchar_t)0xffffffff);
  return 0;
}
