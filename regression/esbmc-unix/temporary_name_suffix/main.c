#define _GNU_SOURCE
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main()
{
  char source[] = "aXXXXXX.c";
  assert(mkstemps(source, 2) >= -1);
  assert(source[0] == 'a' && source[6] != '-' && source[7] == '.');
  assert(mkstemps(source, 5) == -1);
  char plain[] = "XXXXXX";
  assert(mkostemp(plain, 0) >= -1 && plain[5] != '-');
  char name[] = "bXXXXXX";
  mktemp(name);
  assert(name[0] == 0 || (name[0] == 'b' && strlen(name) == 7));
}
