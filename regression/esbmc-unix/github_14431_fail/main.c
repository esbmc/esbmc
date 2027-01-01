#define _GNU_SOURCE
#include <pwd.h>
#include <stdio.h>
#include <grp.h>
#include <assert.h>

int main(void)
{
  FILE *f = fopen("users", "r");
  if (!f)
    return 1;
  int c = fgetc(f);
  assert(c != EOF);
  assert(sizeof(FILE) > 0 && f != stdin);
  return fclose(f);
}
