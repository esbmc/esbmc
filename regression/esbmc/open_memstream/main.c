#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
  char *text;
  size_t size;
  FILE *stream = open_memstream(&text, &size);
  if (!stream)
    return 0;
  fprintf(stream, "%d", 42);
  assert(!ferror(stream));
  fclose(stream);
  assert(text[size] == 0);
  free(text);
}
