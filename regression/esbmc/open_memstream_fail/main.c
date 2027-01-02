#include <assert.h>
#include <stdio.h>

int main(void)
{
  char *text = NULL;
  size_t size = 0;
  FILE *stream = open_memstream(&text, &size);
  if (!stream)
    return 0;
  fclose(stream);
  assert(text == NULL || size == 0);
}
