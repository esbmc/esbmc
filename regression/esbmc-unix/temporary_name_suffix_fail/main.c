#define _GNU_SOURCE
#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

int main()
{
  char source[] = "aXXXXXX.c";
  mkstemps(source, 2);
  assert(source[1] == 'X');
}
