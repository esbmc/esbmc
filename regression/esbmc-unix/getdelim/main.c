#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
ssize_t getdelim(char **, size_t *, int, FILE *);
int main(void)
{
  char *line = NULL;
  size_t size = 0;
  ssize_t n = getdelim(&line, &size, ';', stdin);
  if (n != -1)
  {
    assert(n > 0 && size > (size_t)n);
    assert(line[n] == 0);
  }
  free(line);
}
