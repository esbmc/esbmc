#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
  char *text;
  if (asprintf(&text, "%d", 42) < 0)
    return 0;
  assert(strlen(text) == 2);
  assert(text[1] != '2');
  free(text);
  return 0;
}
