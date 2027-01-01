/* #13721: opening a memory stream does not make writes to others succeed. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  char buffer[8];
  FILE *file = fopen("out", "w");
  FILE *memory = fmemopen(buffer, sizeof buffer, "w");
  if (!file || !memory)
    return 1;
  assert(fputs("hello", file) != EOF);
}
