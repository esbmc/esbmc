/* #13721: each stream has its own error indicator, set by a failed write. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char buffer[8];
  FILE *file = fopen("out", "w");
  FILE *other = fopen("other", "w");
  if (!file || !other)
    return 1;

  int written = fputc(0x1ff, file);
  assert(written == EOF || written == 0xff);
  assert((written == EOF) == (ferror(file) != 0));
  clearerr(file);
  assert(!ferror(file));

  int failed = fputs("hello", file) == EOF;
  FILE *memory = fmemopen(buffer, sizeof buffer, "r");
  if (!memory)
    return 1;
  assert(failed == (ferror(file) != 0));
  assert(!ferror(other));
  assert(fputs("hello", memory) == EOF);
  rewind(file);
  assert(!ferror(file));

  fflush(stdout);
  assert(!ferror(file));
}
