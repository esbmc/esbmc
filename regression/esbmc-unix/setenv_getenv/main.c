#include <assert.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
  if (setenv("MODE", "fast", 1) != 0)
    return 1;
  assert(strcmp(getenv("MODE"), "fast") == 0);
  setenv("MODE", "slow", 0);
  assert(strcmp(getenv("MODE"), "fast") == 0);
  if (setenv("MODE", "slow", 1) == 0)
    assert(strcmp(getenv("MODE"), "slow") == 0);
  assert(setenv("A=B", "1", 1) == -1);

  char text[] = "LANG=C";
  putenv(text);
  assert(strcmp(getenv("LANG"), "C") == 0);
  text[5] = 'D';
  assert(getenv("LANG")[0] == 'D');

  assert(unsetenv("MODE") == 0);
  assert(getenv("MODE") == NULL);
  return 0;
}
