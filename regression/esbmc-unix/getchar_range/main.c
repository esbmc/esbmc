#include <assert.h>
#include <limits.h>
#include <stdio.h>

static int in_range(int c)
{
  return c == EOF || (c >= 0 && c <= UCHAR_MAX);
}

int main(void)
{
  int seen[UCHAR_MAX + 1] = {0};
  int c = getchar();
  assert(in_range(c));
  if (c != EOF)
    seen[c] = 1;
  assert(in_range(getc(stdin)));
  assert(in_range(fgetc(stdin)));
  assert(in_range(getchar_unlocked()));
  assert(in_range(getc_unlocked(stdin)));
}
