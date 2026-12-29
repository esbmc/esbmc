#define _FORTIFY_SOURCE 0
#include <assert.h>
#include <string.h>
#include <strings.h>

int main(void)
{
  char a[] = "abcab";
  assert(index(a, 'b') == a + 1 && rindex(a, 'b') == a + 4);
  assert(index(a, 'z') == NULL && rindex(a, 0) == a + 5);
  assert(bcmp(a, "abd", 2) == 0 && bcmp(a, "abd", 3) != 0);

  // the areas may overlap
  bcopy(a, a + 1, 4);
  assert(a[0] == 'a' && a[1] == 'a' && a[2] == 'b' && a[4] == 'a');

  bzero(a + 1, 2);
  assert(a[0] == 'a' && a[1] == 0 && a[2] == 0 && a[3] == 'c');
}
