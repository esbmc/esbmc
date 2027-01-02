#define _GNU_SOURCE
#include <assert.h>
#include <stdlib.h>
#include <string.h>

int clearenv(void);
char *secure_getenv(const char *name);

int main(void)
{
  if (setenv("A", "1", 1))
    return 0;
  if (clearenv())
    return 0;
  assert(getenv("A"));
}
