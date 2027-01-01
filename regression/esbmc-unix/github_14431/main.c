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
  fgetc(f);
  assert(sizeof(FILE) > 0 && f != stdin);
  return fclose(f);
}
