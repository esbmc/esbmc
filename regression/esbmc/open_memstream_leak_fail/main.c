#include <stdio.h>

int main(void)
{
  char *text;
  size_t size;
  FILE *stream = open_memstream(&text, &size);
  if (stream)
    fclose(stream);
  text = NULL;
}
