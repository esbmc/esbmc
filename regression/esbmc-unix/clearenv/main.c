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
  assert(!getenv("A"));
  assert(!getenv("HOME"));
  if (setenv("A", "2", 1))
    return 0;
  assert(!strcmp(getenv("A"), "2"));

  // Null if the program runs with the privileges of another user
  char *value = secure_getenv("A");
  if (value)
    assert(value[0] == '2' && secure_getenv("A"));
  assert(!secure_getenv("HOME"));
}
