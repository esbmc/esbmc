#include <assert.h>
#include <string.h>

int main(void)
{
  char a[] = "a,b", *p;
  strtok_r(a, ",", &p);
  // the delimiter was overwritten
  assert(a[1] == ',');
}
