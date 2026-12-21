// Issue #12637
#include <string.h>
#include <stdlib.h>
#include <assert.h>
struct S { unsigned char a[2]; };
static struct S g = {{120, 121}};
int main() {
  unsigned char *p = malloc(2);
  if (!p) return 0;
  memcpy(p, (unsigned char *)&g, 2);
  assert(memcmp(p, (unsigned char *)&g, 2) == 0);
}
