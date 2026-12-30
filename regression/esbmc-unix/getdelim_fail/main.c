#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
ssize_t getdelim(char **, size_t *, int, FILE *);
int main(void)
{
  char *line = NULL;
  size_t size = 0;
  if (getdelim(&line, &size, ';', stdin) != -1)
    assert(line == NULL);
}
