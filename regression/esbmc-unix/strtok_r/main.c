#include <assert.h>
#include <string.h>

int main(void)
{
  char a[] = " ab,c", b[] = "x y", *p, *q;

  // two strings at the same time, which strtok cannot do
  assert(strtok_r(a, ", ", &p) == a + 1);
  assert(strcmp(a + 1, "ab") == 0);
  assert(strtok_r(b, " ", &q) == b);
  assert(strtok_r(NULL, ", ", &p) == a + 4);
  assert(strtok_r(NULL, " ", &q) == b + 2);
  assert(strtok_r(NULL, ", ", &p) == NULL);
  assert(strtok_r(NULL, ", ", &p) == NULL);
  assert(strtok_r(NULL, " ", &q) == NULL);

  // the rest of the string as the save pointer
  char c[] = "1;2", *rest = c;
  int n = 0;
  while (strtok_r(rest, ";", &rest))
    n++;
  assert(n == 2);
}
